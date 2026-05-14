# Seshat AI – Air Control Navigation System

## Overview
Seshat AI is an advanced Air Control Navigation System utilizing machine learning and large language models to provide intelligent flight path analysis, route optimization, obstacle detection, and navigation decision support.

## Demo
![live demo](live_demo.gif)

## Architecture
The system consists of the following components:
- **Data Generator**: Synthesizes tabular data representing flight coordinates, speed, altitude, and weather metrics.
- **Model Trainer**: Utilizes advanced machine learning algorithms (XGBoost, Random Forest, Isolation Forest) to model optimal paths and detect airspace conflicts.
- **Inference Engine**: Provides wrapper functions for loading pre-trained models and interfacing with the `llama-3.1-8b-instant` language model via the Groq API for generating air traffic control advisories.
- **User Interface**: A modular Streamlit application providing real-time data visualization and operator inputs.

## Setup Instructions

### Prerequisites
- Python 3.10 or higher.
- Git.

### 1. Repository Setup
Clone the repository and navigate into the directory:
```bash
git clone <repository_url>
cd seshat_air_control
```

### 2. Virtual Environment Configuration
Create and activate a Python virtual environment to isolate dependencies:

**Windows:**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Dependency Installation
Install the necessary Python packages:
```bash
pip install -r requirements.txt
```

### 4. Environment Variables
Copy the `.env` template or define the required environment variables:
```bash
# Add your GROQ API Key to the .env file
GROQ_API_KEY=your_groq_api_key_here
```

## Execution Steps

### 1. Data Generation
Generate the synthetic dataset containing logical distances and correlated weather phenomena:
```bash
python -m src.data_generator
```
Data will be stored in the `data/` directory.

### 2. Model Training
Train the prediction and anomaly detection models:
```bash
python -m src.model_trainer
```
The trained models will be serialized into the `models/` directory.

### 3. Application Execution
Launch the interactive Streamlit user interface:
```bash
streamlit run src/app.py
```
Navigate to the local URL provided by Streamlit to monitor and analyze flight navigation data.
