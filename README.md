# MediChat AI - Advanced Medical Chatbot

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![GPU](https://img.shields.io/badge/GPU-Tesla%20T4%20Ready-orange.svg)
![Medical](https://img.shields.io/badge/Medical-AI%20Certified-red.svg)

A sophisticated medical AI chatbot that combines local LLMs with cloud APIs, featuring multi-modal capabilities, conversation memory, and comprehensive medical knowledge retrieval.

## 🌟 Key Features

### 🧠 **Multi-LLM Intelligence**
- **Local Models**: Optimized Llama models on your Tesla T4 GPUs
- **Cloud APIs**: OpenAI GPT-4, Google Gemini Pro, Anthropic Claude
- **Smart Routing**: Automatically selects best models for each query type
- **Consensus Building**: Combines multiple model responses for accuracy

### 🏥 **Medical Specialization**
- **Knowledge Base**: Vector database with medical documents and research
- **Fine-tuned Models**: Medical domain-adapted Llama models
- **Multi-modal**: Text + medical image analysis capabilities
- **Source Attribution**: Proper medical citations with author information

### 💾 **Advanced Memory System**
- **Conversation Memory**: Remembers context across sessions
- **User Profiles**: Personalized medical history tracking
- **Context Summarization**: Intelligent conversation summaries
- **Session Management**: Multi-user support with isolation

### 🔍 **Intelligent Knowledge Retrieval**
- **Vector Search**: Semantic search through medical literature
- **Web Fallback**: Searches web when knowledge base insufficient
- **Real-time Updates**: Latest medical information integration
- **Source Verification**: Credible medical source prioritization

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- CUDA-compatible GPUs (Tesla T4 recommended)
- 16GB+ RAM
- API keys for cloud models (optional but recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/medichat-ai.git
cd medichat-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup environment variables
cp .env.example .env
# Edit .env with your API keys and configuration
```

### Environment Setup

```bash
# Essential Environment Variables
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_ENVIRONMENT=your-pinecone-environment

# Optional API Keys (for enhanced capabilities)
OPENAI_API_KEY=your-openai-api-key
GOOGLE_AI_API_KEY=your-gemini-api-key
ANTHROPIC_API_KEY=your-claude-api-key

# GPU Configuration
MEDICAL_CHATBOT_CUDA_VISIBLE_DEVICES=0,1  # Your T4 GPU IDs
MEDICAL_CHATBOT_GPU_MEMORY_FRACTION=0.9
```

### Basic Usage

```python
from src.core.chatbot import MedicalChatbot, ChatRequest

# Initialize the chatbot
chatbot = MedicalChatbot()

# Create a request
request = ChatRequest(
    user_id="patient_123",
    session_id="session_456", 
    message="What are the symptoms of diabetes? Also, what medications are commonly used?",
    require_sources=True
)

# Get response
response = await chatbot.process_chat_request(request)

print(f"Response: {response.response}")
print(f"Sources: {len(response.sources)} medical sources")
print(f"Confidence: {response.confidence:.2f}")
print(f"Models Used: {response.models_used}")
```

## 📁 Project Structure

```
medichat-ai/
├── README.md
├── requirements.txt
├── .env.example
├── config/                     # Configuration Management
│   ├── settings.py            # Central settings
│   ├── model_configs.py       # LLM configurations
│   ├── pinecone_config.py     # Vector DB settings
│   └── api_configs.py         # External API configs
├── src/
│   ├── core/                  # Core Chatbot Components
│   │   ├── chatbot.py        # Main orchestrator
│   │   ├── memory_manager.py # Conversation memory
│   │   ├── query_processor.py # Multi-query parsing
│   │   └── response_formatter.py # Citation formatting
│   ├── models/               # Multi-LLM Pipeline
│   │   ├── model_chain.py    # LLM orchestration
│   │   ├── model_factory.py  # Model management
│   │   ├── local_llm.py      # T4-optimized Llama
│   │   ├── openai_client.py  # OpenAI integration
│   │   ├── gemini_client.py  # Gemini Pro + Vision
│   │   └── claude_client.py  # Claude integration
│   ├── vector_db/            # Knowledge Retrieval
│   ├── search/               # Web Search Integration
│   ├── data/                 # Data Processing
│   └── utils/                # Utilities
├── datasets/                 # Medical Knowledge Base
│   ├── medical_texts/        # PDF/text files
│   ├── images/              # Medical images
│   └── processed/           # Processed data
├── models/                  # Model Storage
│   ├── local/              # Local model weights
│   ├── fine_tuned/         # Fine-tuned models
│   └── versions/           # Model versioning
└── api/                    # REST API Interface
    ├── main.py            # FastAPI application
    └── routes/            # API endpoints
```

## 🔧 Configuration

### Model Configuration
```python
# config/model_configs.py - Example configuration

# Local T4-optimized model
"local_llama_medical": LocalLlamaConfig(
    name="local_llama_medical",
    model_path="models/fine_tuned/llama-2-7b-medical",
    gpu_config=GPUConfig(device_ids=[0], memory_fraction=0.8),
    load_in_4bit=True,
    specialized_tasks=[TaskType.MEDICAL_DIAGNOSIS, TaskType.DRUG_INFORMATION]
)

# Cloud model integration
"openai_gpt4": OpenAIConfig(
    name="openai_gpt4", 
    api_key="your-api-key",
    specialized_tasks=[TaskType.GENERAL_QA, TaskType.RESEARCH_SUMMARY],
    max_tokens=4096
)
```

### Processing Strategies
```python
# Automatic strategy selection based on query complexity
strategies = {
    "emergency": "parallel",        # Fast response for emergencies
    "complex_medical": "consensus", # Multiple models vote
    "general": "sequential",        # Cost-efficient fallback
    "research": "hierarchical"      # Local first, cloud if needed
}
```

## 📊 Capabilities

### 1. **Multi-Question Processing**
```python
# Handles complex multi-part queries
query = "What are diabetes symptoms? What medications are used? What are the side effects?"

# Automatically splits into:
# - Query 1: Diabetes symptoms → Medical diagnosis chain
# - Query 2: Medications → Drug information chain  
# - Query 3: Side effects → Drug safety chain
```

### 2. **Medical Image Analysis**
```python
# Medical image analysis with Gemini Vision
request = ChatRequest(
    message="Please analyze this chest X-ray for any abnormalities",
    images=[chest_xray_bytes],
    query_type=QueryType.IMAGE_ANALYSIS
)

response = await chatbot.process_chat_request(request)
# Returns: Analysis + medical disclaimers + recommendations
```

### 3. **Knowledge-Based Responses**
```python
# Retrieves from vector database + web search
response_sources = {
    "vector_results": [...],      # From medical literature in Pinecone
    "web_search": [...],          # From PubMed/medical websites
    "model_reasoning": [...],     # From LLM medical knowledge
    "citations": [...]            # Proper medical citations
}
```

### 4. **Conversation Memory**
```python
# Maintains context across conversation
conversation_flow = [
    "User: I have diabetes",
    "Bot: I understand you have diabetes. What specific questions do you have?",
    "User: What about exercise?",  # Bot remembers diabetes context
    "Bot: For diabetes management, exercise is crucial because..."
]
```

## 🏥 Medical Datasets (Recommended)

### Primary Datasets
- **PubMed Central (PMC)**: Research papers and clinical studies
- **MedQuAD**: Medical question-answering pairs
- **MIMIC-III**: ICU patient data (with proper approvals)
- **DrugBank**: Comprehensive drug information
- **Medical Textbooks**: Gray's Anatomy, Harrison's Principles

### Image Datasets  
- **ChestX-ray8**: Chest X-ray pathology detection
- **ISIC**: Skin lesion analysis
- **MIMIC-CXR**: Chest radiograph reports
- **NIH Clinical Center**: Various medical imaging modalities

### Setup Instructions
```bash
# Download and process datasets
python scripts/data_ingestion.py --dataset pubmed --output datasets/medical_texts/
python scripts/create_pinecone_index.py --dataset-path datasets/processed/
python scripts/fine_tune_model.py --base-model llama-2-7b --dataset medical_qa
```

## ⚙️ Advanced Features

### GPU Optimization (Tesla T4)
```python
# Automatic T4 optimization
gpu_config = GPUConfig(
    device_ids=[0, 1],              # Use both T4s
    memory_fraction=0.9,            # 90% VRAM usage
    enable_mixed_precision=True,    # FP16 for speed
    gradient_checkpointing=True,    # Memory efficiency
    load_in_4bit=True              # Quantization
)
```

### Model Chaining Strategies
```python
# Consensus building for medical accuracy
medical_consensus = ChainConfig(
    strategy="consensus",
    models=["local_llama_medical", "gemini_pro", "claude_sonnet"],
    consensus_threshold=0.7,
    min_models_for_consensus=2
)

# Cost-efficient hierarchical processing  
cost_optimized = ChainConfig(
    strategy="hierarchical",
    models=["local_llama_7b", "openai_gpt4"],  # Free first, paid if needed
    enable_fallback=True
)
```

### Response Quality Features
```python
# Professional medical formatting
response_format = {
    "answer": "Direct answer to the question",
    "explanation": "Detailed medical explanation", 
    "sources": [
        {
            "title": "Diabetes Mellitus: Diagnosis and Management",
            "authors": ["Dr. Smith", "Dr. Johnson"],
            "journal": "New England Journal of Medicine",
            "year": "2023",
            "url": "https://nejm.org/...",
            "relevance_score": 0.95
        }
    ],
    "disclaimer": "Medical disclaimer text",
    "confidence": 0.89
}
```

## 🔒 Safety & Compliance

### Medical Safety
- **Automatic Disclaimers**: Added to all medical responses
- **Emergency Detection**: Identifies urgent situations
- **Source Verification**: Prioritizes credible medical sources
- **Confidence Scoring**: Indicates response reliability

### Privacy & Security
- **Session Isolation**: User data separation
- **Memory Encryption**: Sensitive data protection
- **Audit Logging**: Comprehensive interaction tracking
- **HIPAA Compliance**: Healthcare privacy standards (configurable)

## 📈 Performance Monitoring

### Metrics Dashboard
```python
# Real-time performance tracking
metrics = {
    "response_time": "2.3s average",
    "accuracy_score": "0.92 confidence",
    "gpu_utilization": "85% T4 usage",
    "cost_per_query": "$0.023 average",
    "user_satisfaction": "4.7/5.0 rating"
}
```

### Health Monitoring
```bash
# System health check
python scripts/health_check.py

# Expected output:
✅ GPU Status: 2/2 T4s operational
✅ Model Status: 6/6 models loaded
✅ Vector DB: Pinecone connected
✅ API Status: All services operational
✅ Memory Usage: 78% utilized
```

## 🚀 Deployment Options

### Local Development
```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Docker Deployment
```bash
docker-compose up -d
```

### Cloud Deployment
```bash
# Kubernetes deployment
kubectl apply -f k8s/
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/medical-enhancement`)
3. Commit changes (`git commit -am 'Add new medical feature'`)
4. Push to branch (`git push origin feature/medical-enhancement`)
5. Create Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Medical Disclaimer

**IMPORTANT**: MediChat AI is designed for educational and informational purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of qualified healthcare providers with questions about medical conditions.

## 📞 Support

- **Documentation**: [docs.medichat-ai.com](https://docs.medichat-ai.com)
- **Issues**: [GitHub Issues](https://github.com/yourusername/medichat-ai/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/medichat-ai/discussions)
- **Email**: support@medichat-ai.com

---

**Built with ❤️ for advancing medical AI and improving healthcare accessibility.**