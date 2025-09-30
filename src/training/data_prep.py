"""
Medical Training Data Preparation and Augmentation
Handles medical datasets, instruction formatting, and data augmentation for fine-tuning
"""

import asyncio
import logging
import json
import re
import random
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd
import numpy as np
from datasets import Dataset, DatasetDict, load_dataset
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.model_selection import train_test_split
import spacy

from config import settings
from ..utils.logger import get_logger
from ..utils.exceptions import DataPreparationError

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass

logger = get_logger(__name__)

@dataclass
class DataAugmentationConfig:
    """Configuration for data augmentation"""
    
    # Augmentation techniques
    enable_paraphrasing: bool = True
    enable_entity_replacement: bool = True
    enable_context_variation: bool = True
    enable_difficulty_scaling: bool = True
    
    # Augmentation ratios
    paraphrase_ratio: float = 0.3
    entity_replacement_ratio: float = 0.2
    context_variation_ratio: float = 0.25
    difficulty_scaling_ratio: float = 0.15
    
    # Medical-specific settings
    preserve_medical_terms: bool = True
    maintain_clinical_accuracy: bool = True
    medical_entity_categories: List[str] = field(default_factory=lambda: [
        "DISEASE", "SYMPTOM", "MEDICATION", "PROCEDURE", "ANATOMY", "MEASUREMENT"
    ])

class MedicalDataPreprocessor:
    """Medical data preprocessing and augmentation for fine-tuning"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        # Load medical entities and terminology
        self.medical_entities = self._load_medical_entities()
        self.stop_words = set(stopwords.words('english'))
        
        # Load spaCy model for medical NER (if available)
        try:
            self.nlp = spacy.load("en_core_sci_md")
            self.logger.info("Loaded medical spaCy model")
        except OSError:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                self.logger.warning("Using general spaCy model - install scispacy for better medical processing")
            except OSError:
                self.nlp = None
                self.logger.warning("No spaCy model available - limited text processing")
        
        # Medical instruction templates
        self.instruction_templates = self._load_instruction_templates()
        
        # Common medical abbreviations
        self.medical_abbreviations = self._load_medical_abbreviations()
        
        self.logger.info("Medical data preprocessor initialized")
    
    def _load_medical_entities(self) -> Dict[str, List[str]]:
        """Load medical entities for augmentation"""
        return {
            "symptoms": [
                "fever", "headache", "cough", "fatigue", "nausea", "vomiting",
                "diarrhea", "constipation", "dizziness", "chest pain", "shortness of breath",
                "abdominal pain", "back pain", "muscle pain", "joint pain", "rash",
                "swelling", "bleeding", "bruising", "weight loss", "weight gain",
                "insomnia", "anxiety", "depression", "confusion", "memory loss",
                "blurred vision", "hearing loss", "tinnitus", "palpitations"
            ],
            "diseases": [
                "diabetes", "hypertension", "asthma", "copd", "depression", "anxiety",
                "arthritis", "osteoporosis", "cancer", "heart disease", "stroke",
                "kidney disease", "liver disease", "pneumonia", "bronchitis", "influenza",
                "migraine", "epilepsy", "parkinson's disease", "alzheimer's disease",
                "multiple sclerosis", "fibromyalgia", "lupus", "crohn's disease",
                "ulcerative colitis", "psoriasis", "eczema", "acne", "rosacea"
            ],
            "medications": [
                "aspirin", "ibuprofen", "acetaminophen", "amoxicillin", "lisinopril",
                "metformin", "atorvastatin", "omeprazole", "levothyroxine", "amlodipine",
                "insulin", "warfarin", "prednisone", "hydrochlorothiazide", "metoprolol",
                "sertraline", "fluoxetine", "lorazepam", "alprazolam", "zolpidem",
                "gabapentin", "tramadol", "morphine", "codeine", "oxycodone"
            ],
            "procedures": [
                "blood test", "x-ray", "ct scan", "mri", "ultrasound", "ecg", "ekg",
                "colonoscopy", "endoscopy", "biopsy", "surgery", "catheterization",
                "angioplasty", "chemotherapy", "radiation therapy", "physical therapy",
                "vaccination", "injection", "infusion", "dialysis", "transplant"
            ],
            "anatomy": [
                "heart", "lung", "liver", "kidney", "brain", "spine", "stomach",
                "intestine", "pancreas", "gallbladder", "bladder", "prostate",
                "uterus", "ovary", "thyroid", "adrenal gland", "lymph nodes",
                "bone", "muscle", "joint", "tendon", "ligament", "nerve",
                "artery", "vein", "capillary", "skin", "eye", "ear", "nose", "throat"
            ],
            "measurements": [
                "blood pressure", "heart rate", "temperature", "weight", "height",
                "bmi", "glucose level", "cholesterol", "hemoglobin", "white blood cell count",
                "platelet count", "creatinine", "bun", "liver enzymes", "thyroid hormones",
                "vitamin d", "vitamin b12", "iron", "calcium", "potassium", "sodium"
            ]
        }
    
    def _load_instruction_templates(self) -> Dict[str, List[str]]:
        """Load medical instruction templates for different task types"""
        return {
            "general": [
                "What is {entity}?",
                "Explain {entity} in simple terms.",
                "Can you tell me about {entity}?",
                "Provide information about {entity}.",
                "What should I know about {entity}?",
                "Give me an overview of {entity}."
            ],
            "symptoms": [
                "What are the symptoms of {entity}?",
                "How do I know if I have {entity}?",
                "What are the signs of {entity}?",
                "How does {entity} present clinically?",
                "What symptoms are associated with {entity}?",
                "How can {entity} be recognized?"
            ],
            "diagnosis": [
                "How is {entity} diagnosed?",
                "What tests are used to diagnose {entity}?",
                "How do doctors diagnose {entity}?",
                "What is the diagnostic process for {entity}?",
                "How can {entity} be detected?",
                "What are the diagnostic criteria for {entity}?"
            ],
            "treatment": [
                "How is {entity} treated?",
                "What are the treatment options for {entity}?",
                "How do you manage {entity}?",
                "What medications are used for {entity}?",
                "How can {entity} be cured?",
                "What is the standard treatment for {entity}?"
            ],
            "prevention": [
                "How can {entity} be prevented?",
                "What can I do to avoid {entity}?",
                "Are there preventive measures for {entity}?",
                "How do I reduce my risk of {entity}?",
                "What lifestyle changes help prevent {entity}?",
                "Can {entity} be prevented?"
            ],
            "drug_info": [
                "What is {entity} used for?",
                "How does {entity} work?",
                "What are the side effects of {entity}?",
                "How should {entity} be taken?",
                "What are the interactions with {entity}?",
                "Is {entity} safe during pregnancy?"
            ]
        }
    
    def _load_medical_abbreviations(self) -> Dict[str, str]:
        """Load common medical abbreviations"""
        return {
            "BP": "blood pressure",
            "HR": "heart rate",
            "RR": "respiratory rate",
            "T": "temperature",
            "WBC": "white blood cell count",
            "RBC": "red blood cell count",
            "Hgb": "hemoglobin",
            "Hct": "hematocrit",
            "PLT": "platelet count",
            "BUN": "blood urea nitrogen",
            "Cr": "creatinine",
            "ALT": "alanine aminotransferase",
            "AST": "aspartate aminotransferase",
            "TSH": "thyroid stimulating hormone",
            "T3": "triiodothyronine",
            "T4": "thyroxine",
            "HDL": "high-density lipoprotein",
            "LDL": "low-density lipoprotein",
            "BMI": "body mass index",
            "ECG": "electrocardiogram",
            "EKG": "electrocardiogram",
            "CT": "computed tomography",
            "MRI": "magnetic resonance imaging",
            "US": "ultrasound",
            "CXR": "chest x-ray"
        }
    
    async def prepare_instruction_dataset(
        self,
        raw_data: List[Dict],
        task_type: str = "general",
        max_length: int = 2048,
        include_system_prompt: bool = True
    ) -> List[Dict]:
        """Prepare instruction-following dataset for medical fine-tuning"""
        try:
            self.logger.info(f"Preparing instruction dataset: {len(raw_data)} samples, task_type: {task_type}")
            
            prepared_data = []
            
            for idx, item in enumerate(raw_data):
                try:
                    # Extract components
                    instruction = item.get("instruction", "")
                    input_text = item.get("input", "")
                    output_text = item.get("output", "")
                    
                    if not instruction or not output_text:
                        self.logger.warning(f"Skipping item {idx}: missing instruction or output")
                        continue
                    
                    # Format instruction
                    formatted_instruction = await self._format_instruction(
                        instruction, input_text, task_type, include_system_prompt
                    )
                    
                    # Clean and validate output
                    clean_output = await self._clean_medical_text(output_text)
                    
                    # Add medical disclaimer if needed
                    if await self._needs_medical_disclaimer(instruction, output_text):
                        clean_output += await self._get_medical_disclaimer(task_type)
                    
                    # Create full text for training
                    full_text = f"{formatted_instruction}\n\n### Response:\n{clean_output}"
                    
                    # Truncate if too long
                    if len(full_text) > max_length:
                        full_text = full_text[:max_length]
                        self.logger.warning(f"Truncated item {idx} to {max_length} characters")
                    
                    prepared_data.append({
                        "text": full_text,
                        "instruction": instruction,
                        "input": input_text,
                        "output": clean_output,
                        "task_type": task_type,
                        "length": len(full_text)
                    })
                    
                except Exception as e:
                    self.logger.error(f"Error processing item {idx}: {e}")
                    continue
            
            self.logger.info(f"Successfully prepared {len(prepared_data)} instruction samples")
            return prepared_data
            
        except Exception as e:
            self.logger.error(f"Instruction dataset preparation failed: {e}")
            raise DataPreparationError(f"Instruction dataset preparation failed: {e}")
    
    async def _format_instruction(
        self,
        instruction: str,
        input_text: str,
        task_type: str,
        include_system_prompt: bool
    ) -> str:
        """Format instruction with medical context"""
        
        formatted_parts = []
        
        # Add system prompt if requested
        if include_system_prompt:
            system_prompt = await self._get_system_prompt(task_type)
            formatted_parts.append(f"### System:\n{system_prompt}")
        
        # Add instruction
        formatted_parts.append(f"### Instruction:\n{instruction}")
        
        # Add input if present
        if input_text and input_text.strip():
            formatted_parts.append(f"### Input:\n{input_text}")
        
        return "\n\n".join(formatted_parts)
    
    async def _get_system_prompt(self, task_type: str) -> str:
        """Get system prompt based on task type"""
        system_prompts = {
            "general": (
                "You are a knowledgeable medical AI assistant. Provide accurate, "
                "evidence-based medical information while always emphasizing the "
                "importance of consulting healthcare professionals."
            ),
            "diagnosis": (
                "You are a medical AI assistant specializing in diagnostic information. "
                "Provide educational content about medical conditions while emphasizing "
                "that only qualified healthcare professionals can make accurate diagnoses."
            ),
            "treatment": (
                "You are a medical AI assistant focused on treatment information. "
                "Provide evidence-based treatment information while emphasizing the "
                "importance of professional medical guidance for treatment decisions."
            ),
            "drug_info": (
                "You are a pharmaceutical AI assistant. Provide accurate medication "
                "information including indications, contraindications, and side effects. "
                "Always emphasize consulting healthcare providers before medication changes."
            ),
            "prevention": (
                "You are a preventive medicine AI assistant. Provide evidence-based "
                "information about disease prevention and health promotion while "
                "recommending consultation with healthcare professionals."
            )
        }
        
        return system_prompts.get(task_type, system_prompts["general"])
    
    async def _clean_medical_text(self, text: str) -> str:
        """Clean and standardize medical text"""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Expand medical abbreviations
        for abbrev, full_form in self.medical_abbreviations.items():
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(abbrev) + r'\b'
            text = re.sub(pattern, full_form, text, flags=re.IGNORECASE)
        
        # Standardize medical measurements
        text = re.sub(r'(\d+)\s*mg/dl', r'\1 mg/dL', text)
        text = re.sub(r'(\d+)\s*mmhg', r'\1 mmHg', text, flags=re.IGNORECASE)
        text = re.sub(r'(\d+)\s*bpm', r'\1 BPM', text, flags=re.IGNORECASE)
        
        # Ensure proper sentence ending
        if text and not text.endswith(('.', '!', '?')):
            text += '.'
        
        return text
    
    async def _needs_medical_disclaimer(self, instruction: str, output: str) -> bool:
        """Determine if medical disclaimer is needed"""
        medical_keywords = [
            'diagnos', 'treat', 'medicatio', 'symptom', 'disease', 'condition',
            'prescrib', 'dosage', 'side effect', 'drug', 'therapy'
        ]
        
        text_to_check = (instruction + " " + output).lower()
        
        return any(keyword in text_to_check for keyword in medical_keywords)
    
    async def _get_medical_disclaimer(self, task_type: str) -> str:
        """Get appropriate medical disclaimer"""
        disclaimers = {
            "general": (
                "\n\nImportant: This information is for educational purposes only. "
                "Always consult with qualified healthcare professionals for medical advice, "
                "diagnosis, and treatment decisions."
            ),
            "diagnosis": (
                "\n\nMedical Disclaimer: This information is for educational purposes only "
                "and should not be used for self-diagnosis. Only qualified healthcare "
                "professionals can provide accurate medical diagnoses."
            ),
            "treatment": (
                "\n\nTreatment Disclaimer: This information is for educational purposes only. "
                "Treatment decisions should always be made in consultation with qualified "
                "healthcare professionals who can assess individual circumstances."
            ),
            "drug_info": (
                "\n\nMedication Disclaimer: This information is for educational purposes only. "
                "Never start, stop, or change medications without consulting your healthcare "
                "provider or pharmacist."
            )
        }
        
        return disclaimers.get(task_type, disclaimers["general"])
    
    async def augment_dataset(
        self,
        dataset: List[Dict],
        config: DataAugmentationConfig
    ) -> List[Dict]:
        """Augment medical dataset with various techniques"""
        try:
            self.logger.info(f"Starting data augmentation on {len(dataset)} samples")
            
            augmented_data = dataset.copy()  # Keep original data
            
            if config.enable_paraphrasing:
                paraphrased = await self._paraphrase_instructions(
                    dataset, config.paraphrase_ratio
                )
                augmented_data.extend(paraphrased)
                self.logger.info(f"Added {len(paraphrased)} paraphrased samples")
            
            if config.enable_entity_replacement:
                entity_replaced = await self._replace_medical_entities(
                    dataset, config.entity_replacement_ratio
                )
                augmented_data.extend(entity_replaced)
                self.logger.info(f"Added {len(entity_replaced)} entity-replaced samples")
            
            if config.enable_context_variation:
                context_varied = await self._vary_context(
                    dataset, config.context_variation_ratio
                )
                augmented_data.extend(context_varied)
                self.logger.info(f"Added {len(context_varied)} context-varied samples")
            
            if config.enable_difficulty_scaling:
                difficulty_scaled = await self._scale_difficulty(
                    dataset, config.difficulty_scaling_ratio
                )
                augmented_data.extend(difficulty_scaled)
                self.logger.info(f"Added {len(difficulty_scaled)} difficulty-scaled samples")
            
            # Shuffle augmented data
            random.shuffle(augmented_data)
            
            self.logger.info(f"Data augmentation completed: {len(dataset)} -> {len(augmented_data)} samples")
            return augmented_data
            
        except Exception as e:
            self.logger.error(f"Data augmentation failed: {e}")
            raise DataPreparationError(f"Data augmentation failed: {e}")
    
    async def _paraphrase_instructions(self, dataset: List[Dict], ratio: float) -> List[Dict]:
        """Generate paraphrased versions of instructions"""
        
        paraphrase_templates = {
            "what is": ["explain", "describe", "tell me about", "provide information about"],
            "how is": ["what is the process of", "explain how", "describe the method of"],
            "what are": ["list the", "enumerate the", "identify the", "what would be"],
            "how do": ["what is the way to", "explain the process of", "describe how to"],
            "can you": ["please", "would you", "could you help me"],
            "symptoms": ["signs", "manifestations", "clinical features", "presentations"],
            "treatment": ["therapy", "management", "care", "intervention"],
            "causes": ["risk factors", "etiology", "origins", "factors leading to"]
        }
        
        samples_to_augment = random.sample(dataset, min(int(len(dataset) * ratio), len(dataset)))
        paraphrased = []
        
        for sample in samples_to_augment:
            try:
                instruction = sample["instruction"].lower()
                new_instruction = instruction
                
                # Apply paraphrase templates
                for original, alternatives in paraphrase_templates.items():
                    if original in instruction:
                        replacement = random.choice(alternatives)
                        new_instruction = instruction.replace(original, replacement, 1)
                        break
                
                # Capitalize first letter
                new_instruction = new_instruction[0].upper() + new_instruction[1:] if new_instruction else new_instruction
                
                if new_instruction != sample["instruction"]:
                    paraphrased_sample = sample.copy()
                    paraphrased_sample["instruction"] = new_instruction
                    paraphrased_sample["augmentation_type"] = "paraphrase"
                    paraphrased.append(paraphrased_sample)
                    
            except Exception as e:
                self.logger.warning(f"Failed to paraphrase sample: {e}")
                continue
        
        return paraphrased
    
    async def _replace_medical_entities(self, dataset: List[Dict], ratio: float) -> List[Dict]:
        """Replace medical entities with similar ones"""
        
        samples_to_augment = random.sample(dataset, min(int(len(dataset) * ratio), len(dataset)))
        entity_replaced = []
        
        for sample in samples_to_augment:
            try:
                instruction = sample["instruction"]
                output = sample["output"]
                
                # Find medical entities in the text
                entities_found = []
                
                for entity_type, entity_list in self.medical_entities.items():
                    for entity in entity_list:
                        if entity.lower() in instruction.lower() or entity.lower() in output.lower():
                            entities_found.append((entity, entity_type, entity_list))
                
                if entities_found:
                    # Replace one random entity
                    entity_to_replace, entity_type, entity_list = random.choice(entities_found)
                    replacement_options = [e for e in entity_list if e != entity_to_replace]
                    
                    if replacement_options:
                        replacement = random.choice(replacement_options)
                        
                        new_instruction = instruction.replace(entity_to_replace, replacement)
                        new_output = output.replace(entity_to_replace, replacement)
                        
                        replaced_sample = sample.copy()
                        replaced_sample["instruction"] = new_instruction
                        replaced_sample["output"] = new_output
                        replaced_sample["augmentation_type"] = "entity_replacement"
                        entity_replaced.append(replaced_sample)
                        
            except Exception as e:
                self.logger.warning(f"Failed to replace entities in sample: {e}")
                continue
        
        return entity_replaced
    
    async def _vary_context(self, dataset: List[Dict], ratio: float) -> List[Dict]:
        """Vary context and framing of medical questions"""
        
        context_variations = [
            "As a healthcare provider, ",
            "From a medical perspective, ",
            "In clinical practice, ",
            "For patient education purposes, ",
            "In terms of preventive medicine, ",
            "Regarding treatment options, ",
            "From a diagnostic standpoint, "
        ]
        
        samples_to_augment = random.sample(dataset, min(int(len(dataset) * ratio), len(dataset)))
        context_varied = []
        
        for sample in samples_to_augment:
            try:
                context_prefix = random.choice(context_variations)
                
                varied_sample = sample.copy()
                varied_sample["instruction"] = context_prefix + sample["instruction"].lower()
                varied_sample["augmentation_type"] = "context_variation"
                context_varied.append(varied_sample)
                
            except Exception as e:
                self.logger.warning(f"Failed to vary context for sample: {e}")
                continue
        
        return context_varied
    
    async def _scale_difficulty(self, dataset: List[Dict], ratio: float) -> List[Dict]:
        """Create simplified and detailed versions"""
        
        simplification_prompts = [
            "Explain in simple terms: ",
            "For a general audience: ",
            "In layman's terms: ",
            "Simply put: "
        ]
        
        detailed_prompts = [
            "Provide a detailed explanation of: ",
            "Give a comprehensive overview of: ",
            "Explain in depth: ",
            "Provide clinical details about: "
        ]
        
        samples_to_augment = random.sample(dataset, min(int(len(dataset) * ratio), len(dataset)))
        difficulty_scaled = []
        
        for sample in samples_to_augment:
            try:
                # Create simplified version
                if random.choice([True, False]):
                    prompt = random.choice(simplification_prompts)
                    difficulty_type = "simplified"
                else:
                    prompt = random.choice(detailed_prompts)
                    difficulty_type = "detailed"
                
                scaled_sample = sample.copy()
                scaled_sample["instruction"] = prompt + sample["instruction"].lower()
                scaled_sample["augmentation_type"] = f"difficulty_{difficulty_type}"
                difficulty_scaled.append(scaled_sample)
                
            except Exception as e:
                self.logger.warning(f"Failed to scale difficulty for sample: {e}")
                continue
        
        return difficulty_scaled
    
    async def load_medical_datasets(self, dataset_configs: List[Dict]) -> List[Dict]:
        """Load and combine multiple medical datasets"""
        try:
            all_data = []
            
            for config in dataset_configs:
                dataset_name = config.get("name", "unknown")
                dataset_path = config.get("path", "")
                dataset_type = config.get("type", "json")
                max_samples = config.get("max_samples", None)
                
                self.logger.info(f"Loading dataset: {dataset_name} from {dataset_path}")
                
                try:
                    if dataset_type == "json":
                        data = await self._load_json_dataset(dataset_path, max_samples)
                    elif dataset_type == "csv":
                        data = await self._load_csv_dataset(dataset_path, max_samples)
                    elif dataset_type == "huggingface":
                        data = await self._load_huggingface_dataset(dataset_path, max_samples)
                    else:
                        self.logger.warning(f"Unsupported dataset type: {dataset_type}")
                        continue
                    
                    # Add dataset metadata
                    for item in data:
                        item["dataset_source"] = dataset_name
                    
                    all_data.extend(data)
                    self.logger.info(f"Loaded {len(data)} samples from {dataset_name}")
                    
                except Exception as e:
                    self.logger.error(f"Failed to load dataset {dataset_name}: {e}")
                    continue
            
            self.logger.info(f"Total samples loaded: {len(all_data)}")
            return all_data
            
        except Exception as e:
            self.logger.error(f"Dataset loading failed: {e}")
            raise DataPreparationError(f"Dataset loading failed: {e}")
    
    async def _load_json_dataset(self, path: str, max_samples: Optional[int] = None) -> List[Dict]:
        """Load JSON dataset"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if max_samples and len(data) > max_samples:
            data = random.sample(data, max_samples)
        
        return data
    
    async def _load_csv_dataset(self, path: str, max_samples: Optional[int] = None) -> List[Dict]:
        """Load CSV dataset"""
        df = pd.read_csv(path)
        
        if max_samples and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=42)
        
        return df.to_dict('records')
    
    async def _load_huggingface_dataset(self, dataset_name: str, max_samples: Optional[int] = None) -> List[Dict]:
        """Load dataset from Hugging Face Hub"""
        dataset = load_dataset(dataset_name)
        
        # Handle different dataset structures
        if 'train' in dataset:
            data = dataset['train']
        else:
            # Take first available split
            split_name = list(dataset.keys())[0]
            data = dataset[split_name]
        
        # Convert to list of dicts
        data_list = [dict(item) for item in data]
        
        if max_samples and len(data_list) > max_samples:
            data_list = random.sample(data_list, max_samples)
        
        return data_list
    
    async def split_dataset(
        self,
        dataset: List[Dict],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        stratify_by: Optional[str] = None
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Split dataset into train, validation, and test sets"""
        try:
            assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
            
            # Prepare stratification labels if specified
            stratify_labels = None
            if stratify_by and stratify_by in dataset[0]:
                stratify_labels = [item[stratify_by] for item in dataset]
            
            # First split: train vs (val + test)
            if val_ratio + test_ratio > 0:
                train_data, temp_data = train_test_split(
                    dataset,
                    test_size=val_ratio + test_ratio,
                    random_state=42,
                    stratify=stratify_labels
                )
                
                # Second split: val vs test
                if test_ratio > 0:
                    val_size = val_ratio / (val_ratio + test_ratio)
                    val_data, test_data = train_test_split(
                        temp_data,
                        test_size=1 - val_size,
                        random_state=42,
                        stratify=[item[stratify_by] for item in temp_data] if stratify_by else None
                    )
                else:
                    val_data, test_data = temp_data, []
            else:
                train_data, val_data, test_data = dataset, [], []
            
            self.logger.info(f"Dataset split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
            
            return train_data, val_data, test_data
            
        except Exception as e:
            self.logger.error(f"Dataset splitting failed: {e}")
            raise DataPreparationError(f"Dataset splitting failed: {e}")
    
    def get_dataset_statistics(self, dataset: List[Dict]) -> Dict[str, Any]:
        """Get comprehensive dataset statistics"""
        try:
            stats = {
                "total_samples": len(dataset),
                "avg_instruction_length": 0,
                "avg_output_length": 0,
                "task_type_distribution": {},
                "dataset_source_distribution": {},
                "augmentation_distribution": {}
            }
            
            if not dataset:
                return stats
            
            # Calculate lengths
            instruction_lengths = []
            output_lengths = []
            
            for item in dataset:
                if "instruction" in item:
                    instruction_lengths.append(len(item["instruction"]))
                if "output" in item:
                    output_lengths.append(len(item["output"]))
                
                # Count task types
                task_type = item.get("task_type", "unknown")
                stats["task_type_distribution"][task_type] = stats["task_type_distribution"].get(task_type, 0) + 1
                
                # Count dataset sources
                source = item.get("dataset_source", "unknown")
                stats["dataset_source_distribution"][source] = stats["dataset_source_distribution"].get(source, 0) + 1
                
                # Count augmentation types
                aug_type = item.get("augmentation_type", "original")
                stats["augmentation_distribution"][aug_type] = stats["augmentation_distribution"].get(aug_type, 0) + 1
            
            if instruction_lengths:
                stats["avg_instruction_length"] = np.mean(instruction_lengths)
                stats["median_instruction_length"] = np.median(instruction_lengths)
                stats["max_instruction_length"] = max(instruction_lengths)
            
            if output_lengths:
                stats["avg_output_length"] = np.mean(output_lengths)
                stats["median_output_length"] = np.median(output_lengths)
                stats["max_output_length"] = max(output_lengths)
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Statistics calculation failed: {e}")
            return {"error": str(e)}

# Utility functions
async def create_medical_dataset(
    dataset_configs: List[Dict],
    augmentation_config: Optional[DataAugmentationConfig] = None,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Create complete medical training dataset"""
    
    preprocessor = MedicalDataPreprocessor()
    
    # Load datasets
    raw_data = await preprocessor.load_medical_datasets(dataset_configs)
    
    # Prepare instruction format
    prepared_data = await preprocessor.prepare_instruction_dataset(raw_data)
    
    # Apply augmentation if requested
    if augmentation_config:
        prepared_data = await preprocessor.augment_dataset(prepared_data, augmentation_config)
    
    # Split dataset
    train_data, val_data, test_data = await preprocessor.split_dataset(
        prepared_data, train_ratio, val_ratio, test_ratio
    )
    
    return train_data, val_data, test_data

async def prepare_medical_qa_dataset(
    qa_pairs: List[Tuple[str, str]],
    task_type: str = "general"
) -> List[Dict]:
    """Convert Q&A pairs to instruction format"""
    
    preprocessor = MedicalDataPreprocessor()
    
    formatted_data = []
    for question, answer in qa_pairs:
        formatted_data.append({
            "instruction": question,
            "input": "",
            "output": answer,
            "task_type": task_type
        })
    
    return await preprocessor.prepare_instruction_dataset(formatted_data, task_type)

if __name__ == "__main__":
    # Test data preparation
    async def test_data_prep():
        preprocessor = MedicalDataPreprocessor()
        
        # Sample medical data
        sample_data = [
            {
                "instruction": "What are the symptoms of diabetes?",
                "input": "",
                "output": "Common symptoms of diabetes include increased thirst, frequent urination, unexplained weight loss, increased hunger, blurred vision, fatigue, and slow-healing wounds. These symptoms occur due to elevated blood glucose levels."
            },
            {
                "instruction": "How is hypertension diagnosed?",
                "input": "",
                "output": "Hypertension is diagnosed through multiple blood pressure readings taken on different occasions. A diagnosis is typically made when systolic pressure is consistently 140 mmHg or higher, or diastolic pressure is 90 mmHg or higher."
            },
            {
                "instruction": "What medications are used for asthma?",
                "input": "",
                "output": "Common asthma medications include bronchodilators (like albuterol), inhaled corticosteroids (like fluticasone), and combination inhalers. Long-acting bronchodilators and leukotriene modifiers may also be prescribed."
            }
        ]
        
        print("Testing Medical Data Preprocessor")
        print("=" * 50)
        
        # Test instruction dataset preparation
        print("1. Testing instruction dataset preparation...")
        prepared = await preprocessor.prepare_instruction_dataset(
            sample_data, task_type="general"
        )
        print(f"   Prepared {len(prepared)} samples")
        print(f"   Sample formatted text: {prepared[0]['text'][:200]}...")
        
        # Test data augmentation
        print("\n2. Testing data augmentation...")
        aug_config = DataAugmentationConfig(
            paraphrase_ratio=0.5,
            entity_replacement_ratio=0.3
        )
        augmented = await preprocessor.augment_dataset(sample_data, aug_config)
        print(f"   Original: {len(sample_data)} -> Augmented: {len(augmented)} samples")
        
        # Test dataset statistics
        print("\n3. Testing dataset statistics...")
        stats = preprocessor.get_dataset_statistics(prepared)
        print(f"   Total samples: {stats['total_samples']}")
        print(f"   Avg instruction length: {stats['avg_instruction_length']:.1f}")
        print(f"   Avg output length: {stats['avg_output_length']:.1f}")
        
        # Test dataset splitting
        print("\n4. Testing dataset splitting...")
        train, val, test = await preprocessor.split_dataset(augmented, 0.7, 0.2, 0.1)
        print(f"   Split: Train={len(train)}, Val={len(val)}, Test={len(test)}")
        
        print("\n✓ All tests completed successfully!")
    
    # Run test
    import asyncio
    asyncio.run(test_data_prep())