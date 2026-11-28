# Dynamic Price Optimization of EV Charging

## 1. Project Overview

| Project Detail | Description |
|---|---|
| **Project Name** | Dynamic Price Optimization of EV Charging |
| **Domain** | Artificial Intelligence, Machine Learning and Data Science |
| **Primary Dataset** | Caltech ACN-Data (Adaptive Charging Network) |
| **Programming Language** | Python |

### Objective

To develop a data-driven EV charging price optimization system that analyzes historical EV charging sessions, identifies charging demand patterns, detects different operational conditions using a Hidden Markov Model (HMM), and calculates an optimized charging price based on demand, electricity procurement costs, and grid constraints.

### Project Phases

1. Data Acquisition and Raw Ingestion
2. Data Cleaning and Preprocessing
3. Feature Engineering and Time-Series Construction
4. Hidden Markov Model Development
5. Dynamic Pricing and Optimization

---

## 2. High-Level System Architecture

The system follows a sequential data processing and optimization architecture.


```text
                         CALTECH ACN DATASET
                                  |
                                  v
                    PHASE 1: DATA ACQUISITION
                                  |
                         Raw Data Ingestion
                         Schema Validation
                         Data Profiling
                                  |
                                  v
                   PHASE 2: DATA PREPROCESSING
                                  |
                       Timestamp Standardization
                       Missing Value Handling
                       Duplicate Removal
                       Outlier Detection
                                  |
                                  v
                  PHASE 3: FEATURE ENGINEERING
                                  |
                         Hourly Aggregation
                         Occupancy Calculation
                         Load Features
                         Time-Based Features
                         Feature Normalization
                                  |
                                  v
                   PHASE 4: HIDDEN MARKOV MODEL
                                  |
                            Gaussian HMM
                         Baum-Welch Training
                           Viterbi Decoding
                      Operational State Detection
                                  |
                                  v
                    PHASE 5: PRICE OPTIMIZATION
                                  |
                          Demand Prediction
                           Price Elasticity
                        Grid Penalty Calculation
                       Constrained Optimization
                                  |
                                  v
                            FINAL OUTPUT
                                  |
                         Optimal Charging Price
                              (Rs/kWh)
```


---

## 3. Dataset Architecture

### 3.1 Primary Dataset: Caltech ACN-Data

The project uses the Caltech Adaptive Charging Network (ACN) dataset containing historical EV charging session information.

Important dataset attributes:

| Attribute | Description |
|---|---|
| `connectionTime` | Time when the vehicle connects |
| `disconnectionTime` | Time when the vehicle disconnects |
| `doneChargingTime` | Time when charging is completed |
| `kWhDelivered` | Total energy delivered |
| `sessionID` | Unique charging session identifier |
| `stationID` | Charging station identifier |
| `userID` | User identifier, when available |
| `userInputs` | Additional session information, when available |

### 3.2 Dataset Processing

The raw ACN dataset is converted into structured tabular data using Python and Pandas.

Processing operations:

- JSON extraction and parsing.
- Session-level data extraction.
- Timestamp conversion.
- Data quality validation.
- Missing-value analysis.
- Hourly aggregation.

### 3.3 External Configuration Data

The system uses an external configuration file for electricity procurement costs.

**Configuration file:** `config/grid_tariffs.json`

Proposed Time-of-Day tariff structure:

| Time Period | Time Range | Electricity Cost |
|---|---|---:|
| Off-Peak | 22:00–06:00 | $5.50/kWh |
| Normal | 06:00–17:00 | $7.00/kWh |
| Evening Peak | 17:00–22:00 | $10.50/kWh |


---

## 4. Phase-Wise System Architecture

### Phase 1 — Data Acquisition and Raw Ingestion

**Objective:** Collect and store raw EV charging session data for further processing.

**Input:**
- Caltech ACN JSON dataset.

**Main Operations:**

1. Dataset identification and extraction.
2. JSON data ingestion.
3. Session record extraction.
4. Schema validation.
5. Data type verification.
6. Raw data storage.

**Important Attributes:**

- `sessionID`
- `stationID`
- `connectionTime`
- `disconnectionTime`
- `doneChargingTime`
- `kWhDelivered`

**Expected Output:** Raw structured EV charging session data.

**Expected Storage:**

```text
data/
└── raw/
    └── Caltech_ACN/
        ├── acndata_sessions.json
        └── acndata_sessions (1).json
```

### Phase 2 — Data Cleaning and Preprocessing

**Objective:** Improve data quality and prepare reliable session records for feature engineering.

**Input:** Raw Caltech ACN session data.

**Main Operations:**

1. Timestamp standardization.
2. Timezone normalization.
3. Missing-value detection and handling.
4. Duplicate record identification.
5. Invalid timestamp correction.
6. Zero-energy session filtering.
7. Statistical outlier detection using IQR and Z-score.
8. Session duration calculation.

**Derived Variables and Formulas**

**1. Session Duration**

            Session Duration (minutes) =  Disconnect Time − Connection Time
                                          ----------------------------------
                                                          60

**2. Active Charging Duration**

            Active Charging Minutes = Done Charging Time − Connection Time
                                      ------------------------------------
                                                          60

**3. Idle Duration**

            Idle Duration (minutes) = Disconnect Time − Done Charging Time
                                      --------------------------------------
                                                          60
**4. Charging Rate**

              Charging Rate (kW) =   Energy Delivered (kWh) 
                                    -----------------------------
                                    Active Charging Time (hours)
                                    
**Expected Output:** Cleaned and validated EV charging session dataset.

### Phase 3 — Feature Engineering and Time-Series Construction

**Objective:** Transform individual EV charging sessions into a continuous hourly time-series dataset.

**Input:** Cleaned session dataset from Phase 2.

**Main Operations:**

1. Hourly resampling.
2. Aggregate charging load calculation.
3. Occupancy rate calculation.
4. Arrival rate calculation.
5. Transformer load ratio calculation.
6. Rolling statistical features.
7. Calendar feature extraction.
8. Cyclical time encoding.
9. Feature scaling.
10. Chronological train-validation-test splitting.

**Important Features**

| Feature | Purpose |
|---|---|
| Aggregate Power | Total charging power |
| Occupancy Rate | Charging port utilization |
| Arrival Rate | Number of new charging arrivals |
| Transformer Load Ratio | Transformer utilization |
| Hour of Day | Hourly demand pattern |
| Day of Week | Weekly demand pattern |
| Is Weekend | Weekend indicator |
| Rolling Mean | Demand trend |
| Rolling Standard Deviation | Demand variability |

**Important Formulas**

**1. Occupancy Rate**

                        Occupancy Rate = Occupied Charging Ports 
                                        --------------------------
                                          Total Charging Ports

**2. Transformer Load Ratio**
                        
                        TLR = Aggregate Active Power
                              ----------------------
                              Transformer Capacity


**3. Cyclical Time Encoding**
                        
                        Hour_sin = sin(2 × π × hour / 24)
                        
                        Hour_cos = cos(2 × π × hour / 24)

**Feature Matrix**

The observation matrix is represented as:
                    
                    O = [Aggregate Power, Occupancy Rate, Arrival Rate, Hour_sin, Hour_cos]

**Expected Output:** Hourly feature dataset ready for HMM development.

### Phase 4 — Hidden Markov Model Development

**Objective:** Identify hidden operational charging demand regimes using a Gaussian Hidden Markov Model.

**Input:** Normalized hourly feature matrix from Phase 3.

**Technologies:**

- `hmmlearn`
- `GaussianHMM`
- NumPy
- Scikit-learn

**Model Configuration**

```python
from hmmlearn.hmm import GaussianHMM

model = GaussianHMM(
    n_components=3,
    covariance_type="full",
    n_iter=200,
    random_state=42
)
```

**Three Hidden Operational States**

| Hidden State | Regime | Interpretation |
|---|---|---|
| S1 | Surplus | Low charging load |
| S2 | Baseline | Normal charging demand |
| S3 | Peak | High charging load and grid stress |

**Main Operations:**

1. Observation matrix construction.
2. Gaussian HMM initialization.
3. Baum-Welch model training.
4. Log-likelihood convergence monitoring.
5. Model selection using AIC and BIC.
6. Viterbi state decoding.
7. State transition probability analysis.
8. Operational regime interpretation.

**HMM Components:**

- Initial State Probability (π)
- Transition Probability Matrix (A)
- Emission Probability Distribution (B)

**Expected Outputs:**

- Trained Gaussian HMM model.
- Predicted operational states.
- State transition matrix.
- State probabilities and confidence information.

### Phase 5 — Dynamic Pricing and Optimization

**Objective:** Calculate the optimal EV charging price based on operational conditions, demand elasticity, electricity procurement cost, and grid safety constraints.

**Input:**

- Predicted HMM operational state.
- Hourly demand features.
- Electricity procurement cost.
- Base charging price.
- Grid capacity constraints.

**Main Operations:**

1. Regime-conditioned price elasticity.
2. Demand prediction.
3. Net margin calculation.
4. Grid overload penalty calculation.
5. Constrained price optimization.
6. Regulatory and ethical pricing safeguards.

**Regime-Based Price Elasticity**

| State | Operational Regime | Assumed Elasticity |
|---|---|---:|
| S1 | Surplus | -1.3 |
| S2 | Baseline | -0.8 |
| S3 | Peak | -0.3 |

> These elasticity coefficients are initial model assumptions unless estimated and validated using observed price-response data.

**Demand Function**

                      Q(P | S) = Q_base × (P / P_base)^ε

Where:

- Q = Predicted charging demand.
- P = Dynamic charging price.
- Q_base = Baseline demand.
- P_base = Baseline charging price.
- ε = Price elasticity for the operational state.

**Optimization Objective**

Maximize:

                      Profit = (P − C_wholesale) × Q(P | S) − Grid Overload Penalty

**Grid Overload Penalty**

If Load ≤ Safe Capacity:
                        
                        Penalty = 0

If Load > Safe Capacity:

                        Penalty = κ × (Load − Safe Capacity)^2

**Optimization Technology:**

- SciPy
- `scipy.optimize.minimize`
- SLSQP
- NumPy

**Pricing Constraints**

                        P_min = C_wholesale + δ
                        
                        P_min ≤ P_optimal ≤ P_max

A lifeline pricing safeguard is also included in the proposed design for vehicles with SOC below 15%, limiting the dynamic tariff to the base rate.

**Expected Final Output:**

- Optimal charging price (₹/kWh).
- Predicted demand.
- Expected net margin.
- Grid overload penalty.
- Recommended pricing regime.

---

## 5. Technology Stack

| Technology | Application |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| SciPy | Statistical analysis and optimization |
| Scikit-learn | Feature scaling and preprocessing |
| hmmlearn | Gaussian Hidden Markov Model |
| Joblib | Model serialization |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| JSON | Dataset and tariff configuration |

---

## 6. Proposed Project Directory Structure

The following is a logical project structure. Actual filenames and directories may differ depending on implementation.

```text
EV_charge/
│
├── data/
│   ├── raw/
│   │   └── Caltech_ACN/
│   │
│   └── processed/
│
├── config/
│   └── grid_tariffs.json
│
├── src/
│   ├── phase1_data_acquisition/
│   │
│   ├── phase2_data_cleaning/
│   │
│   ├── phase3_feature_engineering/
│   │
│   ├── phase4_hmm_model/
│   │
│   └── phase5_price_optimization/
│
├── models/
│
├── outputs/
│   ├── visualizations/
│   ├── predictions/
│   └── optimization_results/
│
├── requirements.txt
├── README.md
└── architecture.md
```

---

## 7. End-to-End Data Flow

The complete system follows this sequence:

1. Collect historical EV charging session records from Caltech ACN.
2. Extract session information from the raw JSON files.
3. Clean and preprocess the session records.
4. Generate hourly time-series features.
5. Normalize the feature matrix.
6. Train the Gaussian Hidden Markov Model.
7. Identify the operational charging regime.
8. Estimate demand based on the identified regime.
9. Apply the corresponding price elasticity.
10. Calculate the optimal charging price using constrained optimization.
11. Generate the final pricing recommendation.

---

## 8. Important Design Considerations

- Raw datasets should remain unchanged.
- Data cleaning should be reproducible.
- Missing and invalid values should be handled consistently.
- Train-test splitting should preserve chronological order.
- Feature scaling should avoid data leakage.
- HMM states should be interpreted using their observed feature characteristics.
- Electricity procurement tariffs should remain separate from the HMM observation vector.
- Price elasticity assumptions should be validated before practical use.
- Pricing should respect grid capacity and ethical pricing safeguards.

### Dataset Limitations

Caltech ACN session records provide charging-session information. They do not automatically provide every external variable required by the pricing engine.

Additional inputs such as the following must be separately configured, measured, or explicitly simulated:

- Local DISCOM electricity tariffs.
- Sanctioned transformer capacity.
- Observed consumer response to different prices.
- Vehicle battery State of Charge (SOC), where applicable.

---

## 9. Expected Final System Outcome

The final system aims to connect historical EV charging behavior with intelligent pricing decisions.

| Stage | Description |
|---|---|
| **Input** | Historical EV charging session data |
| **Processing** | Data cleaning and hourly feature engineering |
| **Modeling** | Hidden operational state detection using HMM |
| **Prediction** | Demand estimation based on operational regimes |
| **Optimization** | Dynamic price calculation with economic and grid constraints |
| **Output** | Optimized EV charging tariff in ₹/kWh |









# Dynamic Price Optimization of EV Charging

## 1. Project Overview

The **Dynamic Price Optimization of EV Charging** project develops a data-driven framework for optimizing electric vehicle (EV) charging prices based on charging demand, grid operating conditions, and electricity Time-of-Use (TOU) tariffs.

The system uses historical EV charging session data from the Caltech Adaptive Charging Network (ACN) dataset. It applies data preprocessing, hourly feature engineering, Gaussian Hidden Markov Models (HMM), demand-response modeling, and constrained price optimization.

The system identifies different charging demand conditions and adjusts electricity prices according to the identified operational state while maintaining revenue neutrality.

### Project Details

| Project Detail | Description |
|---|---|
| Project Name | Dynamic Price Optimization of EV Charging |
| Domain | Artificial Intelligence, Machine Learning and Data Science |
| Primary Dataset | Caltech ACN-Data |
| Programming Language | Python |
| HMM Model | Gaussian Hidden Markov Model |
| Optimization Algorithm | L-BFGS-B |
| Electricity Tariff | Southern California Edison (SCE) TOU |

### Project Objectives

- Analyze historical EV charging session patterns.
- Clean and preprocess charging session data.
- Generate hourly charging demand and grid utilization features.
- Identify operational charging conditions using Gaussian HMM.
- Estimate demand response under different pricing conditions.
- Calculate dynamic charging prices using SCE TOU tariffs.
- Maintain revenue neutrality within a tolerance of ±1%.
- Evaluate the pricing strategy through historical backtesting.

---

## 2. High-Level System Architecture

The system follows a sequential architecture consisting of data acquisition, data preprocessing, feature engineering, operational state detection, and dynamic price optimization.

### 2.1 System Workflow

```text
                CALTECH ACN DATASET
                         |
                         v
              PHASE 1: DATA ACQUISITION
                         |
                 Raw JSON Data
                         |
                         v
              PHASE 2: DATA CLEANING
                         |
               Data Preprocessing
               Missing Value Handling
               Timestamp Correction
               Outlier Treatment
                         |
                         v
          PHASE 3: FEATURE ENGINEERING
                         |
               Hourly Aggregation
               Occupancy Rate
               Transformer Load Ratio
               Time-Based Features
                         |
                         v
              PHASE 4: HIDDEN MARKOV MODEL
                         |
                 Gaussian HMM
                         |
                Two Observation Features
                         |
                Operational State Detection
                         |
             --------------------------------
             |              |               |
          Surplus         Nominal       Peak Stress
             |              |               |
             --------------------------------
                         |
                         v
             PHASE 5: PRICE OPTIMIZATION
                         |
                SCE TOU Base Tariff
                         |
                State-Based Pricing
                         |
                Demand Response Model
                         |
                Load Response Model
                         |
                L-BFGS-B Optimization
                         |
                Revenue Neutrality
                         |
                         v
                    FINAL OUTPUT
                         |
               Optimized Charging Prices
               Demand Response Results
               Load Response Results
               Backtesting Evaluation
```

---

## 3. Dataset Architecture

### 3.1 Primary Dataset: Caltech ACN-Data

The project uses the Caltech Adaptive Charging Network (ACN) dataset, which contains historical EV charging session records.

The dataset provides information about vehicle connection times, disconnection times, charging completion times, energy consumption, and charging station usage.

Important dataset attributes include:

| Attribute | Description |
|---|---|
| `sessionID` | Unique charging session identifier |
| `stationID` | Charging station identifier |
| `connectionTime` | Vehicle connection timestamp |
| `disconnectionTime` | Vehicle disconnection timestamp |
| `doneChargingTime` | Charging completion timestamp |
| `kWhDelivered` | Total energy delivered |
| `userID` | User identifier, when available |
| `userInputs` | Additional session information, when available |

### 3.2 Dataset Processing

The raw JSON files are processed using Python and Pandas.

The main operations include:

- Extracting charging session records.
- Converting JSON data into structured DataFrames.
- Standardizing timestamps and time zones.
- Identifying missing values and duplicate records.
- Handling invalid timestamps.
- Calculating charging duration and energy-related variables.
- Preparing cleaned session-level data for hourly aggregation.

### 3.3 Grid and Tariff Configuration

The implemented system uses Southern California Edison (SCE) Time-of-Use electricity tariffs.

The tariff values are implemented directly in `hourly_feature_engineering.py`.

**Weekday Tariff Structure**

| Tariff Category | Electricity Rate |
|---|---:|
| Off-Peak | $0.15/kWh |
| Mid-Peak | $0.28/kWh |
| Peak | $0.48/kWh |

**Weekend Tariff Structure**

| Tariff Category | Electricity Rate |
|---|---:|
| Off-Peak | $0.13/kWh |
| Peak | $0.18/kWh |

These tariffs act as the base electricity prices for the dynamic pricing mechanism.

---

## 4. Phase-Wise System Architecture

### Phase 1 — Data Acquisition

**Objective:** Collect historical EV charging session records for further processing and analysis.

**Input:**
- Caltech ACN JSON datasets.

**Main Operations:**

1. Load the raw ACN JSON files.
2. Extract individual charging session records.
3. Convert session information into structured tabular data.
4. Identify important dataset attributes.
5. Perform initial data inspection.

**Output:**

Raw EV charging session data ready for preprocessing.

### Phase 2 — Data Cleaning and Preprocessing

**Objective:** Improve the quality and consistency of historical EV charging session records.

**Main Operations:**

1. Timestamp standardization.
2. Time-zone normalization.
3. Missing-value identification and handling.
4. Duplicate session verification.
5. Invalid timestamp handling.
6. Charging duration calculation.
7. Active charging duration calculation.
8. Idle duration calculation.
9. Charging rate calculation.
10. Statistical outlier treatment.

**Derived Variables and Formulas**

**1. Session Duration**

Session duration represents the total time between vehicle connection and disconnection.

\[
T_{session} =
\frac{T_{disconnect}-T_{connect}}{60}
\]

**2. Active Charging Duration**

\[
T_{active} =
\frac{T_{done}-T_{connect}}{60}
\]

**3. Idle Duration**

\[
T_{idle} =
\frac{T_{disconnect}-T_{done}}{60}
\]

**4. Charging Rate**

\[
Charging\ Rate =
\frac{Energy\ Delivered\ (kWh)}
{Active\ Charging\ Time\ (hours)}
\]

**Output:**

A cleaned and validated EV charging session dataset.

### Phase 3 — Feature Engineering and Hourly Time-Series Construction

**Objective:** Convert individual EV charging sessions into hourly operational features for grid utilization analysis and HMM development.

The implemented feature engineering process uses charging station occupancy and transformer utilization to represent the charging network's operating conditions.

**Main Operations:**

1. Hourly aggregation of charging sessions.
2. Calculation of aggregate charging load.
3. Calculation of occupancy rate.
4. Calculation of transformer load ratio.
5. Extraction of calendar-based features.
6. Time-series preparation.
7. Feature normalization.

**System Parameters**

| Parameter | Value |
|---|---:|
| Charging Stalls | 54 |
| Transformer Capacity | 150 kW |

**Important Features**

| Feature | Description |
|---|---|
| Occupancy Rate | Proportion of occupied charging stalls |
| Transformer Load Ratio | Ratio of aggregate charging load to transformer capacity |
| Aggregate Power | Total charging power |
| Hour | Hour of the day |
| Day of Week | Day-based charging pattern |
| Weekend Indicator | Identifies weekend observations |

**Important Mathematical Formulas**

**1. Occupancy Rate**

\[
Occupancy\ Rate =
\frac{Occupied\ Charging\ Stalls}{54}
\]

**2. Transformer Load Ratio (TLR)**

\[
TLR_t =
\frac{Aggregate\ Charging\ Load_t}{150}
\]

Here, aggregate charging load is measured in kW.

**3. Feature Normalization**

The occupancy rate and transformer load ratio are normalized before being supplied to the HMM.

**Output:**

An hourly feature dataset containing the normalized operational features required for Hidden Markov Model training.

### Phase 4 — Hidden Markov Model Development

**Objective:** Identify hidden operational charging conditions using a Gaussian Hidden Markov Model.

The implemented HMM uses two normalized continuous observation features instead of the five-feature observation matrix described in the earlier architecture.

**Technology Used:**

- Python
- `hmmlearn`
- `GaussianHMM`
- NumPy
- Scikit-learn

**4.1 HMM Observation Features**

The observation vector is represented as:

\[
\mathbf{o}_t =
\begin{bmatrix}
Occupancy\ Rate_t \\
Transformer\ Load\ Ratio_t
\end{bmatrix}
\]

Therefore, the model uses two normalized continuous features:

1. Occupancy Rate
2. Transformer Load Ratio

**4.2 Gaussian HMM Configuration**

The model uses three hidden operational states and Gaussian emission distributions.

The Gaussian HMM is trained using the available hourly observations.

Its major components are:

- Initial State Probability (\(\pi\))
- State Transition Probability Matrix (\(A\))
- Gaussian Emission Probability Distribution (\(B\))

**4.3 Operational State Identification**

The three hidden states are assigned operational labels based on their mean transformer load.

The states are sorted deterministically according to mean transformer load.

| State Label | Operational State | Interpretation |
|---|---|---|
| 0 | Surplus | Low transformer utilization |
| 1 | Nominal | Normal operating condition |
| 2 | Peak Stress | High transformer utilization |

This ordering ensures consistent interpretation of the hidden states.

**4.4 Main Operations**

1. Construct the normalized observation matrix.
2. Initialize the Gaussian HMM.
3. Train the model using the Baum-Welch algorithm.
4. Monitor model convergence.
5. Decode operational states using the Viterbi algorithm.
6. Analyze state transition probabilities.
7. Assign meaningful operational labels.
8. Generate state predictions for subsequent pricing stages.

**Output:**

- Trained Gaussian HMM model.
- Predicted operational states.
- State transition information.
- Operational regime classifications.

### Phase 5 — Dynamic Pricing and Optimization

**Objective:** Calculate dynamic EV charging prices according to the identified operational state, SCE TOU electricity tariffs, demand response, and revenue neutrality constraints.

The implemented pricing mechanism uses a multiplicative TOU adjustment rather than the additive wholesale-margin formula described in the earlier architecture.

#### 5.1 State-Based Dynamic Pricing

The system adjusts the SCE base tariff according to the identified operational state.

The pricing formula is:

\[
P_{dynamic}(t) =
P_{SCE}(t)\times[1+\delta(S_t,TLR_t)]
\]

Where:

- \(P_{dynamic}(t)\) = Dynamic charging price.
- \(P_{SCE}(t)\) = SCE base electricity tariff.
- \(S_t\) = Identified HMM operational state.
- \(TLR_t\) = Transformer Load Ratio.
- \(\delta\) = State-based pricing adjustment.

**State-Based Price Adjustments**

| Operational State | Pricing Adjustment |
|---|---:|
| Surplus | -30% |
| Nominal | 0% |
| Peak Stress | +5% to +20% |

During surplus conditions, charging prices are reduced to encourage EV charging.

During nominal conditions, the base TOU tariff is maintained.

During peak stress conditions, prices are increased according to transformer utilization to discourage excessive charging demand.

#### 5.2 Demand Response Modeling

The demand response module estimates how charging demand changes when electricity prices change.

The implemented demand response model uses the following price elasticity assumptions:

| Operational State | Price Elasticity |
|---|---:|
| Surplus | -1.2 |
| Nominal | -0.8 |
| Peak Stress | -0.4 |

The demand response relationship is represented by:

\[
Q(P)=Q_{base}
\left(\frac{P}{P_{base}}\right)^\epsilon
\]

Where:

- \(Q(P)\) = Estimated demand at the adjusted price.
- \(Q_{base}\) = Baseline charging demand.
- \(P\) = Dynamic charging price.
- \(P_{base}\) = Base electricity price.
- \(\epsilon\) = Price elasticity.

These elasticity values are model assumptions and should not be interpreted as empirically estimated consumer response coefficients.

**Implementation File:** `phase5_1_demand_response.py`

#### 5.3 Load Response Modeling

The load response module evaluates the effect of dynamic pricing on charging load.

It examines how changes in charging demand influence network utilization and peak charging conditions.

The purpose is to evaluate the potential reduction in charging load under the implemented pricing strategy.

**Implementation File:** `phase5_2_load_response.py`

#### 5.4 Revenue-Neutral Price Optimization

The implemented optimization mechanism uses revenue neutrality as its primary constraint.

The objective is to adjust the charging price schedule while keeping the optimized revenue within ±1% of the baseline revenue.

The revenue neutrality condition is represented as:

\[
\left|
\frac{R_{optimized}-R_{baseline}}
{R_{baseline}}
\right|\times100
\leq 1\%
\]

Where:

- \(R_{optimized}\) = Revenue under optimized prices.
- \(R_{baseline}\) = Revenue under baseline prices.

**Optimization Algorithm:**

`L-BFGS-B` is used through SciPy's optimization framework.

The algorithm performs bounded numerical optimization of the pricing variables under the implemented revenue-neutrality requirements.

**Implementation File:** `pricing_engine.py`

**Output:**

- Optimized charging price schedule.
- Revenue-neutrality evaluation.
- Pricing optimization results.
- Demand and load response results.

---

## 5. Technology Stack

| Technology | Application |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computation |
| SciPy | Statistical computation and optimization |
| Scikit-learn | Feature preprocessing and normalization |
| hmmlearn | Gaussian Hidden Markov Model |
| Joblib | Model serialization |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |

---

## 6. Actual Project Directory Structure

The repository follows a script-based organization with the implementation files maintained inside the `src/` directory.

```text
EV_charge/
│
├── src/
│   ├── cleaned_dataset.py
│   ├── hourly_feature_engineering.py
│   ├── hmm_train_final.py
│   ├── pricing_engine.py
│   ├── phase5_1_demand_response.py
│   └── phase5_2_load_response.py
│
├── trained_models/
│
├── figures/
│
├── outputs/
│
├── data/
│
├── requirements.txt
├── README.md
└── architecture.md
```

The directory structure represents the implemented repository organization. The `trained_models/`, `figures/`, and `outputs/` directories are used for model artifacts, visualizations, and generated results respectively.

---

## 7. End-to-End Working Principle

The complete system operates through the following sequence:

1. Historical EV charging sessions are obtained from the Caltech ACN dataset.
2. Raw JSON records are converted into structured tabular data.
3. Missing values, invalid timestamps, and inconsistent records are handled.
4. Charging duration, idle duration, and charging rate are calculated.
5. Cleaned charging sessions are converted into hourly time-series data.
6. Occupancy rate and transformer load ratio are calculated.
7. The two normalized operational features are supplied to the Gaussian HMM.
8. The HMM identifies Surplus, Nominal, and Peak Stress operating conditions.
9. The corresponding SCE TOU base tariff is selected.
10. State-based pricing adjustments are applied.
11. Demand response and load response are evaluated.
12. The L-BFGS-B optimization engine calculates the optimized pricing schedule.
13. Revenue neutrality is evaluated within the ±1% tolerance.
14. Final pricing and backtesting results are generated.

---

## 8. Backtesting and Performance Evaluation

The implemented system evaluates the pricing strategy through historical backtesting using 2019 charging data.

Backtesting is used to compare the system's performance under the implemented dynamic pricing strategy against the baseline operating conditions.

### Reported Backtesting Results

| Evaluation Metric | Reported Result |
|---|---:|
| Peak Load Reduction | 7.03% |
| Peak-to-Average Ratio (PAR) | 9.280 |
| Congestion Hours Reduction | 8.1% |

These values represent the reported backtesting results of the current implementation.

The metrics are used to evaluate the effectiveness of dynamic pricing in reducing peak charging demand and improving grid utilization.

---

## 9. Implementation Considerations and Dataset Limitations

The implemented system uses historical charging session information to model charging demand and grid operating conditions.

The following considerations are important:

- Raw charging datasets should remain unchanged.
- Data preprocessing should be reproducible.
- Missing and invalid values should be handled consistently.
- Hourly feature generation should preserve chronological order.
- HMM operational states should be interpreted using their observed transformer load characteristics.
- Electricity tariffs should be treated separately from HMM observation features.
- Price elasticity coefficients are assumptions used by the demand response model.
- Revenue neutrality should be maintained within the implemented tolerance.

### Dataset Limitations

The Caltech ACN dataset primarily contains charging-session information.

It does not directly provide all the external information required for a complete real-world pricing system.

Important limitations include:

- Vehicle battery State of Charge (SOC) is not available in the dataset.
- Actual consumer price-response observations are not directly provided.
- SCE TOU electricity tariffs are external

