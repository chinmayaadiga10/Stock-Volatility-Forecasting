# Stock Market Volatility Forecasting Using Deep Learning

### A Comparative Analysis of LSTM, GRU and Transformer Networks

A deep-learning-based financial time-series forecasting project comparing recurrent neural networks and Transformer architectures against traditional volatility forecasting baselines.

---

## 1. Project Overview

Stock market volatility is an important measure of financial risk and uncertainty. Accurate volatility forecasting helps investors, portfolio managers and financial institutions understand changing market conditions and make more informed risk-management decisions.

This project investigates the application of deep learning techniques to stock market volatility forecasting using historical market data from five major National Stock Exchange (NSE) listed companies.

The study implements and compares three deep learning architectures:

- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)
- Transformer Encoder

Their forecasting performance is evaluated against two traditional statistical baselines:

- Historical Volatility (HV)
- Generalized Autoregressive Conditional Heteroskedasticity (GARCH)

The project also includes an interactive Streamlit dashboard for exploring stock-level forecasts, comparing model performance, examining diagnostics and understanding the experimental methodology.

**The primary objective is to conduct a systematic comparative analysis of deep learning architectures for short-horizon stock market volatility forecasting.**

## 2. Dashboard Preview

The project includes an interactive financial analytics dashboard developed using Streamlit. It provides a unified interface for exploring volatility forecasts, comparing model performance and examining the experimental methodology.

The dashboard consists of five major sections.

### 2.1 Overview

The main dashboard providing a consolidated view of the project, selected stocks, forecasting results and key performance indicators.

![Dashboard Overview](assets/dashboard/overview1.png)
![Dashboard Overview](assets/dashboard/overview2.png)

### 2.2 Forecast Explorer

Explore individual stock volatility forecasts, examine actual versus predicted values and investigate the forecasting behaviour of different models.

![Forecast Explorer](assets/dashboard/forecast-explorer1.png)
![Forecast Explorer](assets/dashboard/forecast-explorer2.png)

### 2.3 Model Comparison

Compare LSTM, GRU, Transformer and traditional baseline models using evaluation metrics, rankings and stock-level performance.

![Model Comparison](assets/dashboard/model-comparison.png)

### 2.4 Diagnostics

Examine prediction behaviour, forecast quality and diagnostic information to better understand model performance.

![Diagnostics](assets/dashboard/diagnostics.png)

### 2.5 Methodology

Explore the research methodology, dataset characteristics, feature engineering, model architectures and experimental design.

![Methodology](assets/dashboard/methodology.png)

## 3. Problem Statement

Financial markets exhibit complex temporal behaviour, changing volatility patterns and nonlinear relationships between historical observations.

Traditional statistical approaches such as Historical Volatility and GARCH provide established methods for modelling financial volatility. However, deep learning architectures offer alternative approaches to capturing sequential dependencies and potentially more complex temporal patterns.

This project addresses the following research problem:

*How effectively can LSTM, GRU and Transformer-based deep learning architectures forecast short-term stock market volatility compared with traditional statistical approaches?*

The study evaluates these approaches using a consistent dataset, forecasting horizon, chronological data splitting strategy and evaluation framework.

## 4. Research Objectives

1. Collect and preprocess historical stock market data for selected NSE-listed companies.
2. Develop causally constructed technical and statistical features relevant to volatility forecasting.
3. Implement LSTM, GRU and Transformer Encoder architectures.
4. Establish Historical Volatility and GARCH as traditional forecasting baselines.
5. Evaluate forecasting performance using appropriate error metrics.
6. Compare model performance across multiple stocks.
7. Develop an interactive dashboard to visualize forecasts, diagnostics and comparative results.

## 5. Dataset Description

The study uses historical daily stock market data for five NSE-listed companies.

| Stock Symbol | Company |
|---|---|
| RELIANCE.NS | Reliance Industries |
| HDFCBANK.NS | HDFC Bank |
| INFY.NS | Infosys |
| ICICIBANK.NS | ICICI Bank |
| TCS.NS | Tata Consultancy Services |

### Dataset Characteristics

| Parameter | Description |
|---|---|
| Market | National Stock Exchange of India |
| Data frequency | Daily |
| Historical period | 2015–2026 |
| Input variables | OHLCV and derived features |
| Input sequence length | 30 trading days |
| Forecasting horizon | 5 trading days |
| Number of stocks | 5 |

The raw dataset contains daily market information, including:

- Open
- High
- Low
- Close
- Adjusted Close
- Volume

The data is processed independently for each stock before being used for feature engineering and sequence generation.

## 6. Data Preprocessing and Feature Engineering

The preprocessing pipeline transforms historical market observations into model-ready time-series features.

### 6.1 Data Preprocessing

The preprocessing workflow includes:

- Handling missing observations and warm-up periods.
- Calculating daily logarithmic returns.
- Constructing volatility-related features.
- Generating lagged observations.
- Maintaining chronological ordering.
- Preventing future information from entering historical features.

### 6.2 Feature Engineering

The feature engineering pipeline incorporates several categories of features:

| Feature Category | Description |
|---|---|
| Return features | Daily logarithmic returns and lagged returns |
| Historical volatility | Rolling volatility over multiple windows |
| Parkinson volatility | High-low range-based volatility estimation |
| Price ratios | Derived OHLC relationships |
| Volume features | Volume-based statistical indicators |
| Lag features | Historical observations for temporal modelling |

Features are constructed using information available at the corresponding observation date.

No backward filling is used to introduce future information into earlier observations.

### 6.3 Scaling

StandardScaler is used to normalize model input features.

The scaler is fitted exclusively on training data and subsequently applied to validation and test data.

This prevents information leakage through the feature normalization process.

## 7. Forecasting Methodology

The forecasting problem is formulated as a supervised time-series learning task.

**Input:** Each model receives a sequence of 30 consecutive trading days containing engineered features.

**Target:** The prediction target is the five-day forward realized volatility.

The models learn to estimate future volatility using historical market observations.

### Forecasting Workflow

```mermaid
flowchart TD
    A[Historical NSE Stock Data] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Chronological Data Splitting]
    D --> E[Feature Scaling]
    E --> F[30-Day Sequence Generation]
    F --> G[Deep Learning Models]
    F --> H[Traditional Baselines]
    G --> I[5-Day Volatility Forecasts]
    H --> I
    I --> J[Model Evaluation]
    J --> K[Comparative Analysis]
    K --> L[Interactive Streamlit Dashboard]
```

### 7.1 Chronological Data Splitting

The dataset is divided into training, validation and testing sets using chronological ordering.

| Dataset | Purpose |
|---|---|
| Training | Model parameter optimization |
| Validation | Model monitoring and early stopping |
| Testing | Final out-of-sample performance evaluation |

The project uses a five-day purge between adjacent data partitions to prevent overlapping forward target windows from leaking across split boundaries.

The test dataset is kept separate from model training and validation.

## 8. Deep Learning Architectures

Three neural network architectures are implemented using PyTorch.

### 8.1 Long Short-Term Memory (LSTM)

LSTM is a recurrent neural network architecture designed to learn temporal dependencies using memory cells and gating mechanisms.

Its ability to retain relevant information over sequential observations makes it suitable for financial time-series modelling.

### 8.2 Gated Recurrent Unit (GRU)

GRU is another recurrent architecture that uses update and reset gates to control information flow.

Compared with LSTM, GRU has a simpler gating structure and fewer trainable parameters in the implemented architecture.

### 8.3 Transformer Encoder

The Transformer Encoder uses self-attention mechanisms to learn relationships between observations within an input sequence.

Unlike recurrent architectures, it can process sequence positions through attention-based operations rather than relying exclusively on sequential state updates.

### Model Parameter Comparison

| Architecture | Trainable Parameters |
|---|---:|
| LSTM | 57,921 |
| GRU | 43,969 |
| Transformer | 72,577 |

These parameter counts correspond to the implemented model configurations.

## 9. Traditional Baseline Models

To provide a meaningful comparison against deep learning approaches, the project incorporates two traditional volatility forecasting methods.

### 9.1 Historical Volatility

Historical Volatility estimates future volatility using the statistical variability of historical returns.

The project includes:

- HV-5
- HV-30

These baselines provide relatively simple reference forecasts against which the neural network models can be evaluated.

### 9.2 GARCH

Generalized Autoregressive Conditional Heteroskedasticity (GARCH) models conditional variance as a function of past squared innovations and previous conditional variance.

GARCH provides a traditional econometric approach to modelling volatility clustering and time-varying financial risk.

Including GARCH helps evaluate whether the deep learning architectures offer meaningful advantages over established statistical techniques.

## 10. Model Training

The deep learning models are implemented using PyTorch.

The training engine incorporates the following components:

| Configuration | Implementation |
|---|---|
| Optimizer | AdamW |
| Loss function | Huber Loss |
| Batch size | 32 |
| Maximum epochs | 100 |
| Learning rate scheduling | ReduceLROnPlateau |
| Early stopping | Implemented |
| Gradient clipping | Implemented |
| Device support | CPU and CUDA |

The training pipeline also incorporates deterministic execution controls, validation monitoring and checkpoint management.

Training and validation datasets are used during optimization. The test dataset is reserved for final evaluation.

## 11. Model Evaluation

Model performance is assessed using forecasting error metrics and volatility-specific evaluation measures.

The project includes:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Quasi-Likelihood (QLIKE)
- Normalized QLIKE

These metrics provide complementary perspectives on forecast accuracy and volatility estimation quality.

### Comparative Evaluation

The evaluation framework examines:

1. Overall performance across all five stocks.
2. Individual stock-level performance.
3. Differences between deep learning architectures.
4. Performance relative to Historical Volatility and GARCH.
5. Consistency of forecasting performance across stocks.

Aggregate and stock-level evaluation outputs are maintained in the repository for analysis.

## 12. Repository Structure

```text
Stock-Volatility-Forecasting/
│
├── assets/
│   └── dashboard/
│       ├── overview.png
│       ├── forecast-explorer.png
│       ├── model-comparison.png
│       ├── diagnostics.png
│       └── methodology.png
│
├── dashboard/
│   ├── app.py
│   ├── components/
│   │   ├── data_loader.py
│   │   └── styles.py
│   ├── views/
│   │   ├── overview.py
│   │   ├── forecast_explorer.py
│   │   ├── model_comparison.py
│   │   ├── diagnostics.py
│   │   └── methodology.py
│   ├── data/
│   └── requirements.txt
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   ├── sequences/
│   └── predictions/
│
├── docs/
│   └── colab_setup.md
│
├── models/
│   └── scalers/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_data_preparation.ipynb
│   └── 03_colab_data_loading_check.ipynb
│
├── reports/
│   ├── figures/
│   ├── stage3_methodology_report.md
│   ├── stage4_implementation_report.md
│   ├── baseline_comparison_results.csv
│   ├── baseline_garch_results.csv
│   ├── baseline_hv_results.csv
│   └── validation_summary.json
│
├── results/
│   └── final_figures/
│
├── src/
│   ├── baselines/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── visualization/
│   ├── evaluation.py
│   ├── features.py
│   ├── sequence_builder.py
│   ├── splitter.py
│   └── torch_dataset.py
│
├── tests/
│
├── requirements-colab.txt
├── run_all_tests.py
└── README.md
```

## 13. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Deep learning implementation |
| NumPy | Numerical computation |
| Pandas | Data manipulation |
| Scikit-learn | Feature scaling and preprocessing |
| ARCH | GARCH modelling |
| Matplotlib | Data visualization |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Exploratory analysis and experimentation |
| Google Colab | Cloud-based model development and GPU execution |
| Git and GitHub | Version control and project management |

## 14. Installation and Setup

### Prerequisites

- Python environment compatible with project dependencies.
- Git.
- pip.
- Internet connection for downloading dependencies.

### Clone the Repository

```bash
git clone https://github.com/chinmayaadiga10/Stock-Volatility-Forecasting.git

cd Stock-Volatility-Forecasting
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### Install Dashboard Dependencies

```bash
pip install -r dashboard/requirements.txt
```

The root-level `requirements-colab.txt` is provided for the Google Colab research environment.

Refer to `docs/colab_setup.md` for the corresponding Colab setup instructions.

## 15. Running the Dashboard

From the repository root, execute:

```bash
streamlit run dashboard/app.py
```

Streamlit will launch the application in your browser.

The dashboard uses precomputed prediction and evaluation datasets stored in `dashboard/data/`.

## 16. Running Tests

The project includes automated tests covering important aspects of the data pipeline, feature engineering, sequence generation, model implementation, training and evaluation.

Run the test suite from the repository root:

```bash
python run_all_tests.py
```

Individual test modules are available in the `tests/` directory.

## 17. Limitations

The project has several limitations that should be considered when interpreting its results:

- The study focuses on five selected NSE-listed companies and does not represent the entire Indian equity market.
- The forecasting horizon is limited to five trading days.
- Model performance depends on the historical data period and selected feature set.
- Financial markets are influenced by macroeconomic events, company-specific developments and external factors that may not be fully captured by historical OHLCV observations.
- Historical forecasting performance does not guarantee future predictive performance.
- Deep learning models introduce additional computational and training complexity compared with simpler statistical baselines.

## 18. Future Scope

Potential extensions include:

- Expanding the study to a larger universe of NSE-listed companies.
- Incorporating macroeconomic and market-wide indicators.
- Exploring hybrid statistical and deep learning architectures.
- Evaluating additional Transformer variants.
- Investigating different forecasting horizons.
- Incorporating sentiment and financial news information.
- Extending the framework to portfolio-level volatility forecasting.
- Exploring probabilistic volatility forecasting and uncertainty estimation.

## 19. Conclusion

This project presents a comparative framework for evaluating deep learning architectures in stock market volatility forecasting.

By implementing LSTM, GRU and Transformer Encoder models alongside Historical Volatility and GARCH baselines, the study provides a structured approach to examining alternative forecasting techniques.

The combination of a chronological experimental pipeline, leakage-aware preprocessing, model evaluation and an interactive dashboard makes the project useful for exploring the application of deep learning to financial time-series analysis.

The primary emphasis is on methodological consistency, meaningful model comparison and transparent presentation of experimental results.

## 20. Acknowledgements

This project was developed as part of the undergraduate engineering academic curriculum, with an emphasis on deep learning, financial time-series analysis and applied machine learning.

**Repository:** [Stock-Volatility-Forecasting](https://github.com/chinmayaadiga10/Stock-Volatility-Forecasting)

**Author:** Chinmaya Adiga