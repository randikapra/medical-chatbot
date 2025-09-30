"""
LoRA/QLoRA Fine-tuning Pipeline for Medical Models
Optimized for T4 GPUs with medical dataset support and comprehensive evaluation
"""

import asyncio
import logging
import os
import json
import time
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime
import wandb
from pathlib import Path

# Transformers and PEFT
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer,
    DataCollatorForLanguageModeling, EarlyStoppingCallback,
    BitsAndBytesConfig, GenerationConfig
)
from peft import (
    LoraConfig, TaskType, get_peft_model, PeftModel,
    prepare_model_for_kbit_training, LoraModel
)
from datasets import Dataset, DatasetDict
import evaluate
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

# Local imports
from config import settings, get_model_config, LocalLlamaConfig
from .data_prep import MedicalDataPreprocessor
from .trainer_utils import MedicalTrainingUtilities, MedicalMetrics
from .evaluation import MedicalEvaluator
from ..utils.logger import get_logger
from ..utils.exceptions import TrainingError
from ..utils.gpu_utils import GPUManager

logger = get_logger(__name__)

@dataclass
class FineTuningConfig:
    """Configuration for fine-tuning pipeline"""
    
    # Model configuration
    base_model_path: str
    output_dir: str
    model_max_length: int = 2048
    
    # LoRA configuration
    use_lora: bool = True
    use_qlora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    
    # Quantization configuration
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    
    # Training configuration
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 0.3
    
    # Optimization
    optimizer: str = "adamw_torch"
    lr_scheduler_type: str = "cosine"
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    dataloader_pin_memory: bool = False
    
    # Evaluation and logging
    evaluation_strategy: str = "steps"
    eval_steps: int = 100
    save_steps: int = 100
    logging_steps: int = 10
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_medical_accuracy"
    greater_is_better: bool = True
    
    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.01
    
    # Medical-specific settings
    medical_task_type: str = "general"  # general, diagnosis, drug_info, qa
    max_seq_length: int = 2048
    response_template: str = "\n### Response:"
    instruction_template: str = "### Instruction:"
    
    # Wandb configuration
    use_wandb: bool = True
    wandb_project: str = "medical-llama-finetuning"
    wandb_run_name: Optional[str] = None
    
    # GPU configuration
    device_map: Optional[Dict[str, int]] = None
    max_memory: Optional[Dict[int, str]] = None

class MedicalFineTuner:
    """Medical model fine-tuning pipeline with LoRA/QLoRA support"""
    
    def __init__(self, config: FineTuningConfig):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        
        # Initialize components
        self.gpu_manager = GPUManager()
        self.data_preprocessor = MedicalDataPreprocessor()
        self.training_utils = MedicalTrainingUtilities()
        self.evaluator = MedicalEvaluator()
        
        # Model components
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
        # Training state
        self.training_started = False
        self.best_model_path = None
        self.training_metrics = {}
        
        # Setup directories
        self._setup_directories()
        
        self.logger.info("Medical fine-tuner initialized")
    
    def _setup_directories(self):
        """Setup output directories"""
        os.makedirs(self.config.output_dir, exist_ok=True)
        os.makedirs(f"{self.config.output_dir}/checkpoints", exist_ok=True)
        os.makedirs(f"{self.config.output_dir}/logs", exist_ok=True)
        os.makedirs(f"{self.config.output_dir}/evaluations", exist_ok=True)
    
    async def prepare_model_and_tokenizer(self):
        """Prepare model and tokenizer for fine-tuning"""
        try:
            self.logger.info(f"Loading model and tokenizer from {self.config.base_model_path}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.base_model_path,
                trust_remote_code=True,
                use_fast=True
            )
            
            # Set padding token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            
            # Resize token embeddings if needed
            if self.config.model_max_length > self.tokenizer.model_max_length:
                self.tokenizer.model_max_length = self.config.model_max_length
            
            # Setup quantization config
            quantization_config = None
            if self.config.use_qlora:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=self.config.load_in_4bit,
                    bnb_4bit_compute_dtype=getattr(torch, self.config.bnb_4bit_compute_dtype),
                    bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
                    bnb_4bit_quant_type=self.config.bnb_4bit_quant_type
                )
            
            # Load model
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16,
                "device_map": self.config.device_map or {"": 0},
            }
            
            if quantization_config:
                model_kwargs["quantization_config"] = quantization_config
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.base_model_path,
                **model_kwargs
            )
            
            # Prepare model for k-bit training if using QLoRA
            if self.config.use_qlora:
                self.model = prepare_model_for_kbit_training(self.model)
            
            # Enable gradient checkpointing
            if self.config.gradient_checkpointing:
                self.model.gradient_checkpointing_enable()
            
            # Setup LoRA
            if self.config.use_lora:
                await self._setup_lora()
            
            self.logger.info("Model and tokenizer prepared successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to prepare model and tokenizer: {e}")
            raise TrainingError(f"Model preparation failed: {e}")
    
    async def _setup_lora(self):
        """Setup LoRA configuration"""
        try:
            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=self.config.lora_target_modules,
                bias="none"
            )
            
            self.model = get_peft_model(self.model, peft_config)
            
            # Print trainable parameters
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.model.parameters())
            
            self.logger.info(f"Trainable parameters: {trainable_params:,}")
            self.logger.info(f"Total parameters: {total_params:,}")
            self.logger.info(f"Trainable ratio: {100 * trainable_params / total_params:.2f}%")
            
        except Exception as e:
            raise TrainingError(f"LoRA setup failed: {e}")
    
    async def prepare_datasets(self, train_data: List[Dict], eval_data: List[Dict] = None):
        """Prepare training and evaluation datasets"""
        try:
            self.logger.info(f"Preparing datasets: {len(train_data)} training samples")
            
            # Preprocess data for medical fine-tuning
            processed_train = await self.data_preprocessor.prepare_instruction_dataset(
                train_data,
                task_type=self.config.medical_task_type,
                max_length=self.config.max_seq_length
            )
            
            # Create datasets
            train_dataset = Dataset.from_list(processed_train)
            
            eval_dataset = None
            if eval_data:
                processed_eval = await self.data_preprocessor.prepare_instruction_dataset(
                    eval_data,
                    task_type=self.config.medical_task_type,
                    max_length=self.config.max_seq_length
                )
                eval_dataset = Dataset.from_list(processed_eval)
                self.logger.info(f"Evaluation dataset: {len(eval_data)} samples")
            
            # Tokenize datasets
            def tokenize_function(examples):
                return self._tokenize_examples(examples)
            
            train_dataset = train_dataset.map(
                tokenize_function,
                batched=True,
                remove_columns=train_dataset.column_names,
                desc="Tokenizing training data"
            )
            
            if eval_dataset:
                eval_dataset = eval_dataset.map(
                    tokenize_function,
                    batched=True,
                    remove_columns=eval_dataset.column_names,
                    desc="Tokenizing evaluation data"
                )
            
            self.train_dataset = train_dataset
            self.eval_dataset = eval_dataset
            
            self.logger.info("Datasets prepared successfully")
            
        except Exception as e:
            self.logger.error(f"Dataset preparation failed: {e}")
            raise TrainingError(f"Dataset preparation failed: {e}")
    
    def _tokenize_examples(self, examples):
        """Tokenize examples for training"""
        # Tokenize the full text (instruction + response)
        texts = examples["text"]
        
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding=False,
            max_length=self.config.max_seq_length,
            return_overflowing_tokens=False,
        )
        
        return tokenized
    
    async def setup_trainer(self):
        """Setup the trainer with medical-specific configurations"""
        try:
            # Training arguments
            training_args = TrainingArguments(
                output_dir=f"{self.config.output_dir}/checkpoints",
                num_train_epochs=self.config.num_train_epochs,
                per_device_train_batch_size=self.config.per_device_train_batch_size,
                per_device_eval_batch_size=self.config.per_device_eval_batch_size,
                gradient_accumulation_steps=self.config.gradient_accumulation_steps,
                learning_rate=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                warmup_ratio=self.config.warmup_ratio,
                max_grad_norm=self.config.max_grad_norm,
                
                # Optimization
                optim=self.config.optimizer,
                lr_scheduler_type=self.config.lr_scheduler_type,
                fp16=self.config.fp16,
                bf16=self.config.bf16,
                gradient_checkpointing=self.config.gradient_checkpointing,
                dataloader_pin_memory=self.config.dataloader_pin_memory,
                
                # Evaluation and logging
                evaluation_strategy=self.config.evaluation_strategy,
                eval_steps=self.config.eval_steps,
                save_steps=self.config.save_steps,
                logging_steps=self.config.logging_steps,
                save_total_limit=self.config.save_total_limit,
                load_best_model_at_end=self.config.load_best_model_at_end,
                metric_for_best_model=self.config.metric_for_best_model,
                greater_is_better=self.config.greater_is_better,
                
                # Reporting
                report_to="wandb" if self.config.use_wandb else None,
                run_name=self.config.wandb_run_name or f"medical-finetune-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                
                # Memory optimization
                remove_unused_columns=False,
                dataloader_num_workers=2,
                
                # Misc
                seed=42,
                data_seed=42,
                push_to_hub=False,
            )
            
            # Data collator for completion-only training
            response_template_with_context = f"\n{self.config.response_template}"
            response_template_ids = self.tokenizer.encode(
                response_template_with_context, add_special_tokens=False
            )[2:]  # Remove BOS token if present
            
            data_collator = DataCollatorForCompletionOnlyLM(
                tokenizer=self.tokenizer,
                response_template=response_template_ids,
                instruction_template=self.config.instruction_template,
                mlm=False
            )
            
            # Setup callbacks
            callbacks = []
            if self.config.early_stopping_patience > 0:
                callbacks.append(
                    EarlyStoppingCallback(
                        early_stopping_patience=self.config.early_stopping_patience,
                        early_stopping_threshold=self.config.early_stopping_threshold
                    )
                )
            
            # Custom compute metrics function
            def compute_metrics(eval_pred):
                return self.training_utils.compute_medical_metrics(
                    eval_pred, self.tokenizer, self.config.medical_task_type
                )
            
            # Initialize trainer
            self.trainer = SFTTrainer(
                model=self.model,
                tokenizer=self.tokenizer,
                args=training_args,
                train_dataset=self.train_dataset,
                eval_dataset=self.eval_dataset,
                data_collator=data_collator,
                compute_metrics=compute_metrics if self.eval_dataset else None,
                callbacks=callbacks,
                max_seq_length=self.config.max_seq_length,
                dataset_text_field="text",
                packing=False,  # Don't pack for medical data to maintain context
            )
            
            self.logger.info("Trainer setup completed successfully")
            
        except Exception as e:
            self.logger.error(f"Trainer setup failed: {e}")
            raise TrainingError(f"Trainer setup failed: {e}")
    
    async def start_training(self):
        """Start the fine-tuning process"""
        try:
            self.logger.info("Starting medical model fine-tuning...")
            
            # Initialize wandb if enabled
            if self.config.use_wandb:
                wandb.init(
                    project=self.config.wandb_project,
                    name=self.config.wandb_run_name,
                    config=self.config.__dict__
                )
            
            # Start training
            self.training_started = True
            start_time = time.time()
            
            # Train the model
            train_result = self.trainer.train()
            
            # Training completed
            training_time = time.time() - start_time
            self.logger.info(f"Training completed in {training_time:.2f} seconds")
            
            # Save training metrics
            self.training_metrics = {
                "train_runtime": train_result.metrics.get("train_runtime", 0),
                "train_samples_per_second": train_result.metrics.get("train_samples_per_second", 0),
                "train_steps_per_second": train_result.metrics.get("train_steps_per_second", 0),
                "total_flos": train_result.metrics.get("total_flos", 0),
                "train_loss": train_result.metrics.get("train_loss", 0),
                "training_time": training_time,
            }
            
            # Save the final model
            await self._save_model()
            
            # Run final evaluation
            if self.eval_dataset:
                await self._run_final_evaluation()
            
            # Log completion
            self.logger.info("Fine-tuning completed successfully!")
            self.logger.info(f"Model saved to: {self.best_model_path}")
            
            return {
                "success": True,
                "model_path": self.best_model_path,
                "training_metrics": self.training_metrics
            }
            
        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            raise TrainingError(f"Training failed: {e}")
        
        finally:
            if self.config.use_wandb:
                wandb.finish()
    
    async def _save_model(self):
        """Save the fine-tuned model"""
        try:
            # Create timestamped directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_dir = f"{self.config.output_dir}/final_model_{timestamp}"
            os.makedirs(model_dir, exist_ok=True)
            
            # Save the model
            self.trainer.save_model(model_dir)
            
            # Save tokenizer
            self.tokenizer.save_pretrained(model_dir)
            
            # Save training config
            with open(f"{model_dir}/training_config.json", "w") as f:
                json.dump(self.config.__dict__, f, indent=2, default=str)
            
            # Save metrics
            with open(f"{model_dir}/training_metrics.json", "w") as f:
                json.dump(self.training_metrics, f, indent=2, default=str)
            
            self.best_model_path = model_dir
            self.logger.info(f"Model saved successfully to {model_dir}")
            
        except Exception as e:
            self.logger.error(f"Model saving failed: {e}")
            raise TrainingError(f"Model saving failed: {e}")
    
    async def _run_final_evaluation(self):
        """Run comprehensive evaluation on the fine-tuned model"""
        try:
            self.logger.info("Running final evaluation...")
            
            # Standard evaluation metrics
            eval_results = self.trainer.evaluate()
            
            # Medical-specific evaluation
            medical_eval_results = await self.evaluator.evaluate_medical_model(
                model=self.model,
                tokenizer=self.tokenizer,
                eval_dataset=self.eval_dataset,
                task_type=self.config.medical_task_type
            )
            
            # Combine results
            final_results = {
                **eval_results,
                **medical_eval_results,
                "evaluation_timestamp": datetime.now().isoformat()
            }
            
            # Save evaluation results
            eval_path = f"{self.config.output_dir}/evaluations/final_evaluation.json"
            with open(eval_path, "w") as f:
                json.dump(final_results, f, indent=2, default=str)
            
            self.logger.info(f"Final evaluation completed: {final_results}")
            
        except Exception as e:
            self.logger.error(f"Final evaluation failed: {e}")
    
    async def resume_training(self, checkpoint_path: str):
        """Resume training from a checkpoint"""
        try:
            self.logger.info(f"Resuming training from {checkpoint_path}")
            
            # Resume training
            train_result = self.trainer.train(resume_from_checkpoint=checkpoint_path)
            
            return train_result
            
        except Exception as e:
            self.logger.error(f"Failed to resume training: {e}")
            raise TrainingError(f"Resume training failed: {e}")
    
    def get_training_status(self) -> Dict[str, Any]:
        """Get current training status and metrics"""
        status = {
            "training_started": self.training_started,
            "model_loaded": self.model is not None,
            "trainer_ready": self.trainer is not None,
            "best_model_path": self.best_model_path,
            "training_metrics": self.training_metrics
        }
        
        if self.trainer and hasattr(self.trainer.state, 'log_history'):
            status["training_progress"] = {
                "current_step": self.trainer.state.global_step,
                "max_steps": self.trainer.state.max_steps,
                "current_epoch": self.trainer.state.epoch,
                "best_metric": self.trainer.state.best_metric
            }
        
        return status
    
    async def cleanup(self):
        """Cleanup resources"""
        try:
            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Clear model from memory
            if self.model:
                del self.model
                self.model = None
            
            if self.tokenizer:
                del self.tokenizer
                self.tokenizer = None
            
            self.logger.info("Fine-tuner cleanup completed")
            
        except Exception as e:
            self.logger.error(f"Cleanup failed: {e}")

# Utility functions
async def create_fine_tuner(
    base_model_path: str,
    output_dir: str,
    medical_task_type: str = "general",
    **kwargs
) -> MedicalFineTuner:
    """Create and configure a medical fine-tuner"""
    
    config = FineTuningConfig(
        base_model_path=base_model_path,
        output_dir=output_dir,
        medical_task_type=medical_task_type,
        **kwargs
    )
    
    fine_tuner = MedicalFineTuner(config)
    await fine_tuner.prepare_model_and_tokenizer()
    
    return fine_tuner

async def fine_tune_medical_model(
    base_model_path: str,
    train_data: List[Dict],
    output_dir: str,
    eval_data: List[Dict] = None,
    medical_task_type: str = "general",
    **training_kwargs
) -> Dict[str, Any]:
    """Complete fine-tuning pipeline for medical models"""
    
    try:
        # Create fine-tuner
        fine_tuner = await create_fine_tuner(
            base_model_path=base_model_path,
            output_dir=output_dir,
            medical_task_type=medical_task_type,
            **training_kwargs
        )
        
        # Prepare datasets
        await fine_tuner.prepare_datasets(train_data, eval_data)
        
        # Setup trainer
        await fine_tuner.setup_trainer()
        
        # Start training
        result = await fine_tuner.start_training()
        
        # Cleanup
        await fine_tuner.cleanup()
        
        return result
        
    except Exception as e:
        logger.error(f"Fine-tuning pipeline failed: {e}")
        raise TrainingError(f"Fine-tuning pipeline failed: {e}")

if __name__ == "__main__":
    # Test fine-tuning setup
    async def test_fine_tuner():
        # Sample medical training data
        sample_data = [
            {
                "instruction": "What are the symptoms of diabetes?",
                "input": "",
                "output": "Common symptoms of diabetes include increased thirst, frequent urination, unexplained weight loss, increased hunger, blurred vision, and slow-healing wounds. These symptoms occur due to elevated blood glucose levels and should be evaluated by a healthcare professional for proper diagnosis."
            }
        ]
        
        config = FineTuningConfig(
            base_model_path="models/local/llama-2-7b-chat-hf",
            output_dir="models/fine_tuned/test",
            num_train_epochs=1,
            per_device_train_batch_size=1,
            medical_task_type="general"
        )
        
        fine_tuner = MedicalFineTuner(config)
        
        print("Fine-tuner configuration:")
        print(f"- Base model: {config.base_model_path}")
        print(f"- Output dir: {config.output_dir}")
        print(f"- LoRA enabled: {config.use_lora}")
        print(f"- QLoRA enabled: {config.use_qlora}")
        print(f"- Medical task: {config.medical_task_type}")
        
        # Test model preparation (without actual training)
        try:
            await fine_tuner.prepare_model_and_tokenizer()
            print("✓ Model and tokenizer preparation successful")
        except Exception as e:
            print(f"✗ Model preparation failed: {e}")
        
        await fine_tuner.cleanup()
    
    # Run test
    # asyncio.run(test_fine_tuner())