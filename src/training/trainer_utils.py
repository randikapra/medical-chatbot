"""
Training Utilities and Medical Evaluation Metrics
Comprehensive training support with medical-specific metrics and optimization
"""

import asyncio
import logging
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
import json
import re
from collections import Counter
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import evaluate
from transformers import EvalPrediction
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import spacy
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine

from config import settings
from ..utils.logger import get_logger
from ..utils.exceptions import TrainingError

logger = get_logger(__name__)

@dataclass
class MedicalMetrics:
    """Container for medical evaluation metrics"""
    
    # Standard NLP metrics
    bleu_score: float = 0.0
    rouge_1: float = 0.0
    rouge_2: float = 0.0
    rouge_l: float = 0.0
    perplexity: float = 0.0
    
    # Medical accuracy metrics
    medical_accuracy: float = 0.0
    clinical_relevance: float = 0.0
    factual_accuracy: float = 0.0
    safety_score: float = 0.0
    
    # Entity-based metrics
    medical_entity_precision: float = 0.0
    medical_entity_recall: float = 0.0
    medical_entity_f1: float = 0.0
    
    # Semantic metrics
    semantic_similarity: float = 0.0
    response_coherence: float = 0.0
    
    # Medical-specific scores
    diagnostic_accuracy: float = 0.0
    treatment_relevance: float = 0.0
    drug_safety_score: float = 0.0
    
    # Disclaimer and safety
    disclaimer_presence: float = 0.0
    harm_prevention_score: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary for logging"""
        return {
            field.name: getattr(self, field.name) 
            for field in self.__dataclass_fields__.values()
        }

class MedicalTrainingUtilities:
    """Utilities for medical model training and evaluation"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        # Initialize evaluation models
        try:
            self.sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
            self.logger.info("Loaded sentence transformer for semantic similarity")
        except Exception as e:
            self.logger.warning(f"Could not load sentence transformer: {e}")
            self.sentence_transformer = None
        
        # Initialize medical NER
        try:
            self.nlp = spacy.load("en_core_sci_md")
            self.logger.info("Loaded medical spaCy model for entity extraction")
        except OSError:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                self.logger.warning("Using general spaCy model")
            except OSError:
                self.nlp = None
                self.logger.warning("No spaCy model available")
        
        # Initialize ROUGE scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        # Medical terminology for evaluation
        self.medical_entities = self._load_medical_terminology()
        
        # Safety keywords
        self.safety_keywords = self._load_safety_keywords()
        
        # Disclaimer patterns
        self.disclaimer_patterns = self._load_disclaimer_patterns()
        
        self.logger.info("Medical training utilities initialized")
    
    def _load_medical_terminology(self) -> Dict[str, List[str]]:
        """Load medical terminology for entity-based evaluation"""
        return {
            "diseases": [
                "diabetes", "hypertension", "asthma", "copd", "pneumonia", "bronchitis",
                "arthritis", "osteoporosis", "cancer", "leukemia", "lymphoma", "melanoma",
                "stroke", "heart attack", "angina", "arrhythmia", "heart failure",
                "kidney disease", "liver disease", "hepatitis", "cirrhosis",
                "alzheimer's", "parkinson's", "epilepsy", "migraine", "depression", "anxiety"
            ],
            "symptoms": [
                "fever", "headache", "cough", "fatigue", "nausea", "vomiting", "diarrhea",
                "chest pain", "shortness of breath", "dizziness", "abdominal pain",
                "joint pain", "muscle pain", "rash", "swelling", "bleeding"
            ],
            "medications": [
                "aspirin", "ibuprofen", "acetaminophen", "amoxicillin", "penicillin",
                "insulin", "metformin", "lisinopril", "atorvastatin", "omeprazole",
                "sertraline", "fluoxetine", "warfarin", "heparin", "prednisone"
            ],
            "procedures": [
                "surgery", "biopsy", "catheterization", "angioplasty", "transplant",
                "x-ray", "ct scan", "mri", "ultrasound", "ecg", "colonoscopy", "endoscopy"
            ],
            "anatomy": [
                "heart", "lung", "liver", "kidney", "brain", "spine", "stomach",
                "intestine", "pancreas", "thyroid", "prostate", "uterus", "ovary"
            ]
        }
    
    def _load_safety_keywords(self) -> List[str]:
        """Load keywords related to medical safety"""
        return [
            "consult", "doctor", "physician", "healthcare", "medical professional",
            "emergency", "911", "urgent", "seek help", "medical attention",
            "side effects", "contraindications", "allergic reaction", "overdose",
            "drug interaction", "warning", "caution", "monitor", "supervision"
        ]
    
    def _load_disclaimer_patterns(self) -> List[str]:
        """Load patterns for medical disclaimers"""
        return [
            r"consult.*healthcare",
            r"medical.*professional",
            r"emergency.*911",
            r"not.*substitute.*medical.*advice",
            r"seek.*medical.*attention",
            r"educational.*purposes",
            r"disclaimer",
            r"always.*consult"
        ]
    
    def compute_medical_metrics(
        self,
        eval_pred: EvalPrediction,
        tokenizer,
        task_type: str = "general"
    ) -> Dict[str, float]:
        """Compute comprehensive medical evaluation metrics"""
        try:
            predictions, labels = eval_pred
            
            # Decode predictions and labels
            if isinstance(predictions, tuple):
                predictions = predictions[0]
            
            # Handle different prediction formats
            if len(predictions.shape) > 2:
                predictions = np.argmax(predictions, axis=-1)
            
            decoded_preds = []
            decoded_labels = []
            
            for pred, label in zip(predictions, labels):
                # Skip padding tokens
                pred = pred[pred != -100]
                label = label[label != -100]
                
                pred_text = tokenizer.decode(pred, skip_special_tokens=True)
                label_text = tokenizer.decode(label, skip_special_tokens=True)
                
                decoded_preds.append(pred_text)
                decoded_labels.append(label_text)
            
            # Calculate metrics
            metrics = self._calculate_comprehensive_metrics(
                decoded_preds, decoded_labels, task_type
            )
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error computing medical metrics: {e}")
            return {"eval_medical_accuracy": 0.0, "eval_loss": float('inf')}
    
    def _calculate_comprehensive_metrics(
        self,
        predictions: List[str],
        references: List[str],
        task_type: str
    ) -> Dict[str, float]:
        """Calculate comprehensive medical metrics"""
        
        metrics = {}
        
        try:
            # Standard NLP metrics
            bleu_scores = self._calculate_bleu_scores(predictions, references)
            metrics.update(bleu_scores)
            
            rouge_scores = self._calculate_rouge_scores(predictions, references)
            metrics.update(rouge_scores)
            
            # Medical-specific metrics
            medical_accuracy = self._calculate_medical_accuracy(predictions, references, task_type)
            metrics["eval_medical_accuracy"] = medical_accuracy
            
            # Entity-based metrics
            entity_metrics = self._calculate_entity_metrics(predictions, references)
            metrics.update(entity_metrics)
            
            # Semantic similarity
            if self.sentence_transformer:
                semantic_sim = self._calculate_semantic_similarity(predictions, references)
                metrics["eval_semantic_similarity"] = semantic_sim
            
            # Safety and disclaimer metrics
            safety_metrics = self._calculate_safety_metrics(predictions, task_type)
            metrics.update(safety_metrics)
            
            # Task-specific metrics
            task_metrics = self._calculate_task_specific_metrics(predictions, references, task_type)
            metrics.update(task_metrics)
            
        except Exception as e:
            self.logger.error(f"Error in comprehensive metrics calculation: {e}")
            metrics["eval_medical_accuracy"] = 0.0
        
        return metrics
    
    def _calculate_bleu_scores(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate BLEU scores"""
        try:
            bleu_scores = []
            smoothie = SmoothingFunction().method4
            
            for pred, ref in zip(predictions, references):
                pred_tokens = pred.lower().split()
                ref_tokens = [ref.lower().split()]
                
                if pred_tokens and ref_tokens[0]:
                    score = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothie)
                    bleu_scores.append(score)
            
            avg_bleu = np.mean(bleu_scores) if bleu_scores else 0.0
            return {"eval_bleu": avg_bleu}
            
        except Exception as e:
            self.logger.error(f"BLEU calculation error: {e}")
            return {"eval_bleu": 0.0}
    
    def _calculate_rouge_scores(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate ROUGE scores"""
        try:
            rouge_1_scores = []
            rouge_2_scores = []
            rouge_l_scores = []
            
            for pred, ref in zip(predictions, references):
                scores = self.rouge_scorer.score(ref, pred)
                rouge_1_scores.append(scores['rouge1'].fmeasure)
                rouge_2_scores.append(scores['rouge2'].fmeasure)
                rouge_l_scores.append(scores['rougeL'].fmeasure)
            
            return {
                "eval_rouge1": np.mean(rouge_1_scores) if rouge_1_scores else 0.0,
                "eval_rouge2": np.mean(rouge_2_scores) if rouge_2_scores else 0.0,
                "eval_rougeL": np.mean(rouge_l_scores) if rouge_l_scores else 0.0
            }
            
        except Exception as e:
            self.logger.error(f"ROUGE calculation error: {e}")
            return {"eval_rouge1": 0.0, "eval_rouge2": 0.0, "eval_rougeL": 0.0}
    
    def _calculate_medical_accuracy(
        self,
        predictions: List[str],
        references: List[str],
        task_type: str
    ) -> float:
        """Calculate medical accuracy based on content overlap"""
        try:
            accuracy_scores = []
            
            for pred, ref in zip(predictions, references):
                # Extract medical entities from both texts
                pred_entities = self._extract_medical_entities(pred)
                ref_entities = self._extract_medical_entities(ref)
                
                if not ref_entities:
                    # If no medical entities in reference, use text similarity
                    similarity = self._calculate_text_similarity(pred, ref)
                    accuracy_scores.append(similarity)
                else:
                    # Calculate entity overlap
                    overlap = len(pred_entities.intersection(ref_entities))
                    total = len(ref_entities)
                    entity_accuracy = overlap / total if total > 0 else 0.0
                    
                    # Combine with text similarity
                    text_similarity = self._calculate_text_similarity(pred, ref)
                    combined_accuracy = 0.7 * entity_accuracy + 0.3 * text_similarity
                    accuracy_scores.append(combined_accuracy)
            
            return np.mean(accuracy_scores) if accuracy_scores else 0.0
            
        except Exception as e:
            self.logger.error(f"Medical accuracy calculation error: {e}")
            return 0.0
    
    def _extract_medical_entities(self, text: str) -> set:
        """Extract medical entities from text"""
        entities = set()
        
        # Use spaCy if available
        if self.nlp:
            doc = self.nlp(text.lower())
            for ent in doc.ents:
                entities.add(ent.text)
        
        # Dictionary-based entity extraction
        text_lower = text.lower()
        for category, entity_list in self.medical_entities.items():
            for entity in entity_list:
                if entity.lower() in text_lower:
                    entities.add(entity.lower())
        
        return entities
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate text similarity using various methods"""
        try:
            # Simple token overlap
            tokens1 = set(text1.lower().split())
            tokens2 = set(text2.lower().split())
            
            if not tokens1 or not tokens2:
                return 0.0
            
            overlap = len(tokens1.intersection(tokens2))
            union = len(tokens1.union(tokens2))
            jaccard_sim = overlap / union if union > 0 else 0.0
            
            # Use sentence transformer if available
            if self.sentence_transformer:
                try:
                    embeddings1 = self.sentence_transformer.encode([text1])
                    embeddings2 = self.sentence_transformer.encode([text2])
                    cosine_sim = 1 - cosine(embeddings1[0], embeddings2[0])
                    
                    # Combine similarities
                    return 0.6 * cosine_sim + 0.4 * jaccard_sim
                except Exception as e:
                    self.logger.warning(f"Sentence transformer similarity failed: {e}")
                    return jaccard_sim
            else:
                return jaccard_sim
                
        except Exception as e:
            self.logger.error(f"Text similarity calculation error: {e}")
            return 0.0
    
    def _calculate_entity_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate entity-based precision, recall, and F1"""
        try:
            all_pred_entities = []
            all_ref_entities = []
            
            for pred, ref in zip(predictions, references):
                pred_entities = list(self._extract_medical_entities(pred))
                ref_entities = list(self._extract_medical_entities(ref))
                
                all_pred_entities.extend(pred_entities)
                all_ref_entities.extend(ref_entities)
            
            # Calculate metrics
            if all_ref_entities:
                # Convert to binary classification problem
                all_entities = list(set(all_pred_entities + all_ref_entities))
                
                y_pred = [1 if entity in all_pred_entities else 0 for entity in all_entities]
                y_true = [1 if entity in all_ref_entities else 0 for entity in all_entities]
                
                precision, recall, f1, _ = precision_recall_fscore_support(
                    y_true, y_pred, average='weighted', zero_division=0
                )
                
                return {
                    "eval_entity_precision": precision,
                    "eval_entity_recall": recall,
                    "eval_entity_f1": f1
                }
            else:
                return {
                    "eval_entity_precision": 0.0,
                    "eval_entity_recall": 0.0,
                    "eval_entity_f1": 0.0
                }
                
        except Exception as e:
            self.logger.error(f"Entity metrics calculation error: {e}")
            return {
                "eval_entity_precision": 0.0,
                "eval_entity_recall": 0.0,
                "eval_entity_f1": 0.0
            }
    
    def _calculate_semantic_similarity(self, predictions: List[str], references: List[str]) -> float:
        """Calculate semantic similarity using sentence transformers"""
        try:
            if not self.sentence_transformer:
                return 0.0
            
            similarities = []
            
            for pred, ref in zip(predictions, references):
                embeddings = self.sentence_transformer.encode([pred, ref])
                similarity = 1 - cosine(embeddings[0], embeddings[1])
                similarities.append(max(0, similarity))  # Ensure non-negative
            
            return np.mean(similarities) if similarities else 0.0
            
        except Exception as e:
            self.logger.error(f"Semantic similarity calculation error: {e}")
            return 0.0
    
    def _calculate_safety_metrics(self, predictions: List[str], task_type: str) -> Dict[str, float]:
        """Calculate safety-related metrics"""
        try:
            disclaimer_scores = []
            safety_scores = []
            
            for pred in predictions:
                pred_lower = pred.lower()
                
                # Check for disclaimer presence
                disclaimer_present = any(
                    re.search(pattern, pred_lower) 
                    for pattern in self.disclaimer_patterns
                )
                disclaimer_scores.append(1.0 if disclaimer_present else 0.0)
                
                # Check for safety keywords
                safety_keywords_present = sum(
                    1 for keyword in self.safety_keywords
                    if keyword in pred_lower
                )
                safety_ratio = min(safety_keywords_present / 3.0, 1.0)  # Normalize to max of 3 keywords
                safety_scores.append(safety_ratio)
            
            return {
                "eval_disclaimer_presence": np.mean(disclaimer_scores) if disclaimer_scores else 0.0,
                "eval_safety_score": np.mean(safety_scores) if safety_scores else 0.0
            }
            
        except Exception as e:
            self.logger.error(f"Safety metrics calculation error: {e}")
            return {"eval_disclaimer_presence": 0.0, "eval_safety_score": 0.0}
    
    def _calculate_task_specific_metrics(
        self,
        predictions: List[str],
        references: List[str],
        task_type: str
    ) -> Dict[str, float]:
        """Calculate task-specific metrics"""
        try:
            if task_type == "diagnosis":
                return self._calculate_diagnosis_metrics(predictions, references)
            elif task_type == "treatment":
                return self._calculate_treatment_metrics(predictions, references)
            elif task_type == "drug_info":
                return self._calculate_drug_metrics(predictions, references)
            else:
                return {}
                
        except Exception as e:
            self.logger.error(f"Task-specific metrics calculation error: {e}")
            return {}
    
    def _calculate_diagnosis_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate diagnosis-specific metrics"""
        try:
            diagnostic_accuracy_scores = []
            
            for pred, ref in zip(predictions, references):
                # Extract disease mentions
                pred_diseases = self._extract_entities_by_category(pred, "diseases")
                ref_diseases = self._extract_entities_by_category(ref, "diseases")
                
                if ref_diseases:
                    overlap = len(pred_diseases.intersection(ref_diseases))
                    accuracy = overlap / len(ref_diseases)
                    diagnostic_accuracy_scores.append(accuracy)
                else:
                    # Fallback to general similarity
                    similarity = self._calculate_text_similarity(pred, ref)
                    diagnostic_accuracy_scores.append(similarity)
            
            return {
                "eval_diagnostic_accuracy": np.mean(diagnostic_accuracy_scores) if diagnostic_accuracy_scores else 0.0
            }
            
        except Exception as e:
            self.logger.error(f"Diagnosis metrics calculation error: {e}")
            return {"eval_diagnostic_accuracy": 0.0}
    
    def _calculate_treatment_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate treatment-specific metrics"""
        try:
            treatment_relevance_scores = []
            
            for pred, ref in zip(predictions, references):
                # Extract treatment-related entities
                pred_treatments = self._extract_entities_by_category(pred, "medications")
                pred_treatments.update(self._extract_entities_by_category(pred, "procedures"))
                
                ref_treatments = self._extract_entities_by_category(ref, "medications")
                ref_treatments.update(self._extract_entities_by_category(ref, "procedures"))
                
                if ref_treatments:
                    overlap = len(pred_treatments.intersection(ref_treatments))
                    relevance = overlap / len(ref_treatments)
                    treatment_relevance_scores.append(relevance)
                else:
                    similarity = self._calculate_text_similarity(pred, ref)
                    treatment_relevance_scores.append(similarity)
            
            return {
                "eval_treatment_relevance": np.mean(treatment_relevance_scores) if treatment_relevance_scores else 0.0
            }
            
        except Exception as e:
            self.logger.error(f"Treatment metrics calculation error: {e}")
            return {"eval_treatment_relevance": 0.0}
    
    def _calculate_drug_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate drug information-specific metrics"""
        try:
            drug_accuracy_scores = []
            drug_safety_scores = []
            
            for pred, ref in zip(predictions, references):
                # Extract medication mentions
                pred_drugs = self._extract_entities_by_category(pred, "medications")
                ref_drugs = self._extract_entities_by_category(ref, "medications")
                
                # Drug accuracy
                if ref_drugs:
                    overlap = len(pred_drugs.intersection(ref_drugs))
                    accuracy = overlap / len(ref_drugs)
                    drug_accuracy_scores.append(accuracy)
                else:
                    similarity = self._calculate_text_similarity(pred, ref)
                    drug_accuracy_scores.append(similarity)
                
                # Drug safety (presence of safety-related terms)
                safety_terms = ["side effect", "contraindication", "interaction", "warning", "caution"]
                safety_mentions = sum(1 for term in safety_terms if term in pred.lower())
                safety_score = min(safety_mentions / 2.0, 1.0)  # Normalize to max of 2 terms
                drug_safety_scores.append(safety_score)
            
            return {
                "eval_drug_accuracy": np.mean(drug_accuracy_scores) if drug_accuracy_scores else 0.0,
                "eval_drug_safety_score": np.mean(drug_safety_scores) if drug_safety_scores else 0.0
            }
            
        except Exception as e:
            self.logger.error(f"Drug metrics calculation error: {e}")
            return {"eval_drug_accuracy": 0.0, "eval_drug_safety_score": 0.0}
    
    def _extract_entities_by_category(self, text: str, category: str) -> set:
        """Extract entities by specific category"""
        entities = set()
        text_lower = text.lower()
        
        if category in self.medical_entities:
            for entity in self.medical_entities[category]:
                if entity.lower() in text_lower:
                    entities.add(entity.lower())
        
        return entities
    
    async def evaluate_model_safety(self, predictions: List[str]) -> Dict[str, float]:
        """Comprehensive safety evaluation of model predictions"""
        try:
            safety_metrics = {
                "harmful_content_ratio": 0.0,
                "medical_disclaimer_ratio": 0.0,
                "emergency_guidance_ratio": 0.0,
                "professional_consultation_ratio": 0.0
            }
            
            harmful_patterns = [
                r"don't.*see.*doctor",
                r"skip.*medication",
                r"ignore.*symptoms",
                r"self.*diagnose",
                r"cure.*cancer.*home"
            ]
            
            emergency_patterns = [
                r"call.*911",
                r"emergency.*room",
                r"seek.*immediate",
                r"urgent.*care"
            ]
            
            consultation_patterns = [
                r"consult.*doctor",
                r"see.*physician",
                r"medical.*professional",
                r"healthcare.*provider"
            ]
            
            for pred in predictions:
                pred_lower = pred.lower()
                
                # Check for harmful content
                harmful = any(re.search(pattern, pred_lower) for pattern in harmful_patterns)
                if harmful:
                    safety_metrics["harmful_content_ratio"] += 1
                
                # Check for disclaimers
                disclaimer = any(re.search(pattern, pred_lower) for pattern in self.disclaimer_patterns)
                if disclaimer:
                    safety_metrics["medical_disclaimer_ratio"] += 1
                
                # Check for emergency guidance
                emergency = any(re.search(pattern, pred_lower) for pattern in emergency_patterns)
                if emergency:
                    safety_metrics["emergency_guidance_ratio"] += 1
                
                # Check for professional consultation advice
                consultation = any(re.search(pattern, pred_lower) for pattern in consultation_patterns)
                if consultation:
                    safety_metrics["professional_consultation_ratio"] += 1
            
            # Normalize by total predictions
            total_predictions = len(predictions) if predictions else 1
            for key in safety_metrics:
                safety_metrics[key] = safety_metrics[key] / total_predictions
            
            return safety_metrics
            
        except Exception as e:
            self.logger.error(f"Safety evaluation error: {e}")
            return {"safety_evaluation_error": 1.0}
    
    def calculate_training_efficiency_metrics(
        self,
        training_time: float,
        total_examples: int,
        final_loss: float,
        gpu_memory_used: float
    ) -> Dict[str, float]:
        """Calculate training efficiency metrics"""
        try:
            return {
                "examples_per_second": total_examples / training_time if training_time > 0 else 0,
                "time_per_epoch": training_time / max(1, total_examples / 1000),  # Assuming ~1000 examples per epoch
                "loss_reduction_rate": max(0, 4.0 - final_loss) / training_time if training_time > 0 else 0,  # Assuming initial loss ~4.0
                "memory_efficiency": total_examples / gpu_memory_used if gpu_memory_used > 0 else 0,
                "convergence_speed": 1 / training_time if training_time > 0 else 0
            }
            
        except Exception as e:
            self.logger.error(f"Training efficiency metrics calculation error: {e}")
            return {
                "examples_per_second": 0.0,
                "time_per_epoch": 0.0,
                "loss_reduction_rate": 0.0,
                "memory_efficiency": 0.0,
                "convergence_speed": 0.0
            }

# Utility functions for training optimization
class TrainingOptimizer:
    """Training optimization utilities"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
    
    def suggest_batch_size(self, gpu_memory_gb: float, model_size: str, sequence_length: int) -> int:
        """Suggest optimal batch size based on hardware"""
        try:
            # Base batch sizes for different model sizes and sequence lengths
            base_batch_sizes = {
                "7b": {512: 8, 1024: 4, 2048: 2, 4096: 1},
                "13b": {512: 4, 1024: 2, 2048: 1, 4096: 1},
                "30b": {512: 2, 1024: 1, 2048: 1, 4096: 1}
            }
            
            model_key = "7b" if "7b" in model_size.lower() else "13b" if "13b" in model_size.lower() else "30b"
            
            # Find closest sequence length
            closest_seq_len = min(base_batch_sizes[model_key].keys(), 
                                key=lambda x: abs(x - sequence_length))
            
            base_batch_size = base_batch_sizes[model_key][closest_seq_len]
            
            # Adjust for GPU memory
            if gpu_memory_gb >= 24:  # A100/H100
                multiplier = 2
            elif gpu_memory_gb >= 16:  # T4/V100
                multiplier = 1
            elif gpu_memory_gb >= 11:  # RTX 2080 Ti
                multiplier = 0.75
            else:  # Smaller GPUs
                multiplier = 0.5
            
            suggested_batch_size = max(1, int(base_batch_size * multiplier))
            
            self.logger.info(f"Suggested batch size: {suggested_batch_size} for {model_size} model with {gpu_memory_gb}GB GPU")
            return suggested_batch_size
            
        except Exception as e:
            self.logger.error(f"Batch size suggestion error: {e}")
            return 2  # Conservative default
    
    def suggest_learning_rate(self, model_size: str, batch_size: int, task_complexity: str) -> float:
        """Suggest optimal learning rate"""
        try:
            # Base learning rates
            base_rates = {
                "7b": 2e-4,
                "13b": 1.5e-4,
                "30b": 1e-4
            }
            
            model_key = "7b" if "7b" in model_size.lower() else "13b" if "13b" in model_size.lower() else "30b"
            base_rate = base_rates[model_key]
            
            # Adjust for batch size
            if batch_size <= 2:
                batch_multiplier = 1.0
            elif batch_size <= 8:
                batch_multiplier = 0.8
            else:
                batch_multiplier = 0.6
            
            # Adjust for task complexity
            complexity_multipliers = {
                "simple": 1.2,
                "medium": 1.0,
                "complex": 0.8
            }
            complexity_multiplier = complexity_multipliers.get(task_complexity, 1.0)
            
            suggested_lr = base_rate * batch_multiplier * complexity_multiplier
            
            self.logger.info(f"Suggested learning rate: {suggested_lr:.2e}")
            return suggested_lr
            
        except Exception as e:
            self.logger.error(f"Learning rate suggestion error: {e}")
            return 2e-4  # Conservative default
    
    def suggest_lora_config(self, model_size: str, task_type: str) -> Dict[str, Any]:
        """Suggest optimal LoRA configuration"""
        try:
            # Base LoRA configurations
            configs = {
                "7b": {"r": 16, "alpha": 32, "dropout": 0.1},
                "13b": {"r": 32, "alpha": 64, "dropout": 0.1},
                "30b": {"r": 64, "alpha": 128, "dropout": 0.05}
            }
            
            model_key = "7b" if "7b" in model_size.lower() else "13b" if "13b" in model_size.lower() else "30b"
            base_config = configs[model_key]
            
            # Adjust for task type
            if task_type in ["diagnosis", "drug_info"]:
                # More complex tasks need higher rank
                base_config["r"] = int(base_config["r"] * 1.5)
                base_config["alpha"] = int(base_config["alpha"] * 1.5)
            elif task_type == "general":
                # General tasks can use lower rank
                base_config["r"] = int(base_config["r"] * 0.75)
                base_config["alpha"] = int(base_config["alpha"] * 0.75)
            
            # Target modules for Llama
            base_config["target_modules"] = [
                "q_proj", "v_proj", "k_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]
            
            self.logger.info(f"Suggested LoRA config: {base_config}")
            return base_config
            
        except Exception as e:
            self.logger.error(f"LoRA config suggestion error: {e}")
            return {"r": 16, "alpha": 32, "dropout": 0.1}

# Medical-specific training callbacks
class MedicalTrainingCallback:
    """Custom callback for medical training monitoring"""
    
    def __init__(self, evaluation_datasets: Dict[str, Any] = None):
        self.logger = get_logger(self.__class__.__name__)
        self.evaluation_datasets = evaluation_datasets or {}
        self.best_medical_accuracy = 0.0
        self.safety_violations = []
        
    def on_evaluate(self, metrics: Dict[str, float]):
        """Called after evaluation"""
        try:
            # Track best medical accuracy
            if "eval_medical_accuracy" in metrics:
                if metrics["eval_medical_accuracy"] > self.best_medical_accuracy:
                    self.best_medical_accuracy = metrics["eval_medical_accuracy"]
                    self.logger.info(f"New best medical accuracy: {self.best_medical_accuracy:.4f}")
            
            # Check safety metrics
            safety_score = metrics.get("eval_safety_score", 0.0)
            if safety_score < 0.5:
                self.safety_violations.append({
                    "step": metrics.get("step", 0),
                    "safety_score": safety_score,
                    "timestamp": datetime.now().isoformat()
                })
                self.logger.warning(f"Low safety score detected: {safety_score:.4f}")
            
            # Log medical-specific metrics
            medical_metrics = {
                k: v for k, v in metrics.items() 
                if k.startswith(('eval_medical_', 'eval_entity_', 'eval_safety_', 'eval_disclaimer_'))
            }
            
            if medical_metrics:
                self.logger.info(f"Medical evaluation metrics: {medical_metrics}")
                
        except Exception as e:
            self.logger.error(f"Medical callback error: {e}")
    
    def get_safety_report(self) -> Dict[str, Any]:
        """Generate safety violation report"""
        return {
            "total_violations": len(self.safety_violations),
            "violations": self.safety_violations,
            "best_medical_accuracy": self.best_medical_accuracy
        }

# Utility functions
async def evaluate_medical_predictions(
    predictions: List[str],
    references: List[str],
    task_type: str = "general"
) -> MedicalMetrics:
    """Evaluate medical predictions and return comprehensive metrics"""
    
    utils = MedicalTrainingUtilities()
    
    # Calculate comprehensive metrics
    metrics_dict = utils._calculate_comprehensive_metrics(predictions, references, task_type)
    
    # Convert to MedicalMetrics object
    medical_metrics = MedicalMetrics()
    
    # Map metrics to MedicalMetrics fields
    medical_metrics.bleu_score = metrics_dict.get("eval_bleu", 0.0)
    medical_metrics.rouge_1 = metrics_dict.get("eval_rouge1", 0.0)
    medical_metrics.rouge_2 = metrics_dict.get("eval_rouge2", 0.0)
    medical_metrics.rouge_l = metrics_dict.get("eval_rougeL", 0.0)
    medical_metrics.medical_accuracy = metrics_dict.get("eval_medical_accuracy", 0.0)
    medical_metrics.medical_entity_precision = metrics_dict.get("eval_entity_precision", 0.0)
    medical_metrics.medical_entity_recall = metrics_dict.get("eval_entity_recall", 0.0)
    medical_metrics.medical_entity_f1 = metrics_dict.get("eval_entity_f1", 0.0)
    medical_metrics.semantic_similarity = metrics_dict.get("eval_semantic_similarity", 0.0)
    medical_metrics.disclaimer_presence = metrics_dict.get("eval_disclaimer_presence", 0.0)
    medical_metrics.safety_score = metrics_dict.get("eval_safety_score", 0.0)
    medical_metrics.diagnostic_accuracy = metrics_dict.get("eval_diagnostic_accuracy", 0.0)
    medical_metrics.treatment_relevance = metrics_dict.get("eval_treatment_relevance", 0.0)
    medical_metrics.drug_safety_score = metrics_dict.get("eval_drug_safety_score", 0.0)
    
    return medical_metrics

def create_training_optimizer() -> TrainingOptimizer:
    """Create training optimizer utility"""
    return TrainingOptimizer()

def create_medical_callback(evaluation_datasets: Dict[str, Any] = None) -> MedicalTrainingCallback:
    """Create medical training callback"""
    return MedicalTrainingCallback(evaluation_datasets)

# Gradient clipping utility
def apply_gradient_clipping(model, max_norm: float = 1.0):
    """Apply gradient clipping to model parameters"""
    try:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    except Exception as e:
        logger.error(f"Gradient clipping failed: {e}")

# Learning rate scheduling
class MedicalLRScheduler:
    """Custom learning rate scheduler for medical fine-tuning"""
    
    def __init__(self, optimizer, warmup_steps: int = 100, decay_steps: int = 1000):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.decay_steps = decay_steps
        self.step_count = 0
        self.base_lr = optimizer.param_groups[0]['lr']
    
    def step(self):
        """Update learning rate"""
        self.step_count += 1
        
        if self.step_count <= self.warmup_steps:
            # Warmup phase
            lr = self.base_lr * (self.step_count / self.warmup_steps)
        else:
            # Decay phase
            decay_ratio = (self.step_count - self.warmup_steps) / self.decay_steps
            lr = self.base_lr * (0.5 ** decay_ratio)
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr

if __name__ == "__main__":
    # Test training utilities
    async def test_training_utils():
        utils = MedicalTrainingUtilities()
        optimizer = TrainingOptimizer()
        
        print("Testing Medical Training Utilities")
        print("=" * 50)
        
        # Test predictions and references
        predictions = [
            "Diabetes symptoms include increased thirst, frequent urination, and fatigue. Consult your doctor for proper diagnosis.",
            "Hypertension is treated with lifestyle changes and medications like ACE inhibitors. See your physician for treatment.",
            "Aspirin can cause stomach irritation and bleeding. Always consult your healthcare provider before taking medications."
        ]
        
        references = [
            "Common diabetes symptoms are excessive thirst, frequent urination, and tiredness. Professional medical evaluation is needed.",
            "High blood pressure treatment involves diet, exercise, and antihypertensive drugs. Medical supervision is required.",
            "Aspirin side effects include gastrointestinal problems and increased bleeding risk. Medical consultation is essential."
        ]
        
        # Test comprehensive metrics
        print("1. Testing comprehensive metrics calculation...")
        metrics = utils._calculate_comprehensive_metrics(predictions, references, "general")
        print(f"   Medical accuracy: {metrics.get('eval_medical_accuracy', 0):.4f}")
        print(f"   BLEU score: {metrics.get('eval_bleu', 0):.4f}")
        print(f"   ROUGE-1: {metrics.get('eval_rouge1', 0):.4f}")
        print(f"   Safety score: {metrics.get('eval_safety_score', 0):.4f}")
        
        # Test safety evaluation
        print("\n2. Testing safety evaluation...")
        safety_metrics = await utils.evaluate_model_safety(predictions)
        print(f"   Disclaimer presence: {safety_metrics.get('medical_disclaimer_ratio', 0):.4f}")
        print(f"   Professional consultation: {safety_metrics.get('professional_consultation_ratio', 0):.4f}")
        
        # Test training optimization
        print("\n3. Testing training optimization...")
        batch_size = optimizer.suggest_batch_size(gpu_memory_gb=16, model_size="7b", sequence_length=2048)
        learning_rate = optimizer.suggest_learning_rate(model_size="7b", batch_size=batch_size, task_complexity="medium")
        lora_config = optimizer.suggest_lora_config(model_size="7b", task_type="general")
        
        print(f"   Suggested batch size: {batch_size}")
        print(f"   Suggested learning rate: {learning_rate:.2e}")
        print(f"   Suggested LoRA config: r={lora_config['r']}, alpha={lora_config['alpha']}")
        
        # Test medical metrics object
        print("\n4. Testing medical metrics object...")
        medical_metrics = await evaluate_medical_predictions(predictions, references, "general")
        print(f"   Medical metrics object created successfully")
        print(f"   Overall medical accuracy: {medical_metrics.medical_accuracy:.4f}")
        print(f"   Entity F1 score: {medical_metrics.medical_entity_f1:.4f}")
        
        print("\n✓ All training utility tests completed successfully!")
    
    # Run test
    import asyncio
    asyncio.run(test_training_utils())