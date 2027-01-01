# 🩺 Maternal Health Risk Predictor | Binary AdaBoost & LIME Explainability

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Handling-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Array%20Ops-013243?style=flat&logo=numpy&logoColor=white)
![AdaBoost](https://img.shields.io/badge/Model-AdaBoost-yellowgreen?style=flat)
![LIME](https://img.shields.io/badge/XAI-LIME-purple?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://maternal-health-risk-2-target-lime.streamlit.app/)

## 📌 Overview

This repository hosts an interactive, self-contained **Streamlit** web application that predicts a patient's binary maternal health risk directly from six routine physiological vital signs and immediately explains the model's reasoning using **LIME (Local Interpretable Model-agnostic Explanations)**. Built as a single-patient risk-triage tool trained on data from the official **[UCI Maternal Health Risk Dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk)** (Dataset ID `863`), the dashboard turns raw vital-sign entries into a transparent probability readout alongside local feature-attribution charts on the very same screen.

Unlike the separate 3-class research and dual-architecture deployment suite in this portfolio (`Low Risk`, `Mid Risk`, and `High Risk` using CatBoost), this edition frames the problem as a **binary classification task**: **Low Risk** versus **Elevated Risk** (combining `mid risk` and `high risk` cases). The underlying pipeline pairs a **`Yeo-Johnson` `PowerTransformer`** with an **`AdaBoost` classifier** inside a serialized scikit-learn pipeline, achieving **76.67% accuracy** and **0.5842 Log Loss** on held-out evaluation records while executing entirely in-process with zero external API dependencies.

The application follows a clean, two-file modular design: `streamlit_app.py` manages the form UI, dynamic result theming, probability progress bars, and layout components, while `function.py` loads the cached model artifacts, builds structured Pandas inputs, runs local inference, and produces three synchronized LIME views. Whether a visitor tests the hosted demo or runs the project locally, every calculation stays reproducible inside one lightweight Python environment with clear, categorized error routing.

🔗 **Try it live** at [maternal-health-risk-2-target-lime.streamlit.app](https://maternal-health-risk-2-target-lime.streamlit.app/). Because this hosted app executes preprocessing, `AdaBoost` inference, and LIME explanation generation entirely in-process using the bundled `2-Label-Maternal-Health-Risk-Model/` artifacts, no separate API server, database connection, or personal API key is needed. You can adjust any of the six vital signs directly in your browser and inspect both the binary risk probability breakdown and all three local explanation views immediately.

> ⚠️ **Medical Disclaimer:** This application is built strictly for educational, research, and portfolio demonstration purposes. Its predictions are produced by a machine learning model trained on historical tabular records (`446` patient instances) and it is **not** a certified medical device. It must never be used to diagnose, screen, or replace professional obstetric evaluation.

---

## ✨ Key Features

* 📝 **Guided clinical input form with physiological bounds.** Captures all six maternal vital signs inside a two-column `st.form` container that prevents premature script reruns while a user adjusts individual fields. Built-in minimum and maximum bounds (`Age: 10-70`, `SystolicBP: 70-160`, `DiastolicBP: 49-100`, `BS: 6.0-19.0`, `BodyTemp: 98.0-103.0`, `HeartRate: 60-90`) protect the inference pipeline from accidental typos and out-of-range inputs before prediction even begins.
* ⚡ **Instant in-process binary risk classification.** Evaluates each patient submission directly inside the Streamlit server process using the cached `best_model_final.joblib` pipeline (`Yeo-Johnson PowerTransformer` followed by `AdaBoost`). After submission, a color-coded result card clearly distinguishes **Low Risk** (medical cyan and green accents) from **Elevated Risk** (alert red accents) alongside the model's top confidence percentage without any external API latency.
* 📊 **Dual-class probability breakdown with progress bars.** Displays exact percentage probabilities for both **Low Risk** and **Elevated Risk** inside the summary card and immediately below it using dedicated Streamlit progress bars. Showing both class probabilities together helps reviewers tell a decisive high-confidence prediction apart from a borderline case where clinical follow-up and additional context would matter most.
* 🧠 **Three synchronized LIME explainability views.** Calls `LimeTabularExplainer` locally with the cached background dataset (`lime_training_data.npy`) to explain every prediction through an interactive dark-mode-styled HTML widget, a static Matplotlib bar chart annotated with signed impact values, and a plain-text bullet list of feature impact weights. Pairing three visual formats makes the reasoning easy to inspect on both desktop monitors and quick mobile checks.
* 🛡️ **Categorized local error handling and recovery.** Wraps model loading, DataFrame preparation, inference, and LIME explanation inside structured exception routers that classify failures into **Data Error**, **Model Error**, **LIME Error**, **System Error**, or **Unknown Error** banners. Instead of exposing confusing Python tracebacks to end users, every failure surfaces a readable message and halts cleanly with `st.stop()` so downstream steps never execute on invalid state.
* 🚀 **Zero-API monolithic deployment.** Runs completely standalone with no FastAPI microservice, cloud database, or API key required to test predictions. Loading the heavy `.joblib` and `.npy` artifacts once per worker via `@st.cache_resource` keeps repeat patient evaluations responsive while preserving a straightforward installation path for developers who want to clone, inspect, and run the dashboard locally in under two minutes.

---

## 🎯 Context & Problem Statement

Before reviewing individual charts or deployment steps, it helps to state plainly what clinical and engineering friction this application is designed to address. Maternal mortality remains a critical global health challenge, particularly in clinics where specialist review is scarce and frontline staff must triage routine patient measurements rapidly without dedicated decision-support tooling.

### 🏥 The Problem
1. **Delayed detection of escalating maternal risk.** In busy or resource-constrained clinical settings, subtle warning patterns across blood pressure, blood glucose, body temperature, and heart rate can easily be overlooked during quick manual screening. Without a fast way to synthesize those six routine vital signs into a clear preliminary signal, elevated-risk patients may wait longer for closer evaluation than they should.
2. **Low trust in opaque machine learning scores.** Even when a predictive model performs well on paper, clinicians and reviewers are understandably reluctant to trust a bare label such as "Elevated Risk" with zero supporting justification. When an application hides which specific measurements pushed the prediction upward or downward, users cannot sanity-check the output against clinical intuition or spot questionable sensor readings.

### 💡 The Solution
* 🩺 **Rapid binary triage workflow.** The dashboard collects the exact six non-invasive vital signs already recorded during routine checkups and delivers an immediate **Low Risk** versus **Elevated Risk** assessment paired with calibrated probability percentages. Grouping `mid risk` and `high risk` into a single elevated-risk alert keeps the screening decision intentionally simple when the goal is flagging patients who merit closer attention first.
* 🧠 **Transparent, feature-level local explanations.** Every prediction is followed automatically by a local **LIME** breakdown anchored to the `elevated risk` class (label `1`), surfacing the exact vital-sign thresholds and numeric contribution weights behind the score. By pairing the prediction directly with its explanation, the interface turns a black-box classifier output into an auditable summary that reviewers can inspect immediately.

### 🩺 Six Non-Invasive Input Features

| Feature | Column Name | Form Range | Unit | Clinical Relevance |
| :--- | :--- | :---: | :---: | :--- |
| **Patient Age** | `Age` | `10 - 70` | Years | Baseline maternal demographic risk factor |
| **Systolic Blood Pressure** | `SystolicBP` | `70 - 160` | mmHg | Upper arterial pressure; key marker for hypertension and preeclampsia |
| **Diastolic Blood Pressure** | `DiastolicBP` | `49 - 100` | mmHg | Lower arterial pressure; complements systolic pressure screening |
| **Blood Glucose / Sugar** | `BS` | `6.0 - 19.0` | mmol/L | Flags elevated blood sugar and gestational diabetes risk |
| **Body Temperature** | `BodyTemp` | `98.0 - 103.0` | °F | Highlights fever or acute physiological infection signals |
| **Heart Rate** | `HeartRate` | `60 - 90` | BPM | Resting cardiovascular load indicator |

---

## 🤔 Why This Project Was Built

This project was created to explore a **simplified, action-oriented binary formulation** of the **[UCI Maternal Health Risk Dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk)** alongside my separate 3-class research repository. In real triage workflows, distinguishing `low risk` from any degree of elevated risk (`mid` or `high`) can offer stronger separation and cleaner probability feedback on compact tabular datasets than forcing a single small model to separate overlapping middle boundaries.

From an engineering perspective, this repository also demonstrates how to ship a **completely self-contained Explainable AI web application** with minimal operational complexity. Bundling the fitted `Yeo-Johnson PowerTransformer`, `AdaBoost` classifier, and pre-encoded LIME background matrix directly alongside a clean Streamlit frontend lets any recruiter, reviewer, or student open the live URL and verify predictions plus explanations instantaneously with no cold backend services to wake up.

---

## 📊 Quantitative Metrics

The serialized model (`2-Label-Maternal-Health-Risk-Model/best_model_final.joblib`) is an **`AdaBoostClassifier`** preceded by a **`Yeo-Johnson` `PowerTransformer`** inside a unified scikit-learn pipeline. It was trained on a binary target derived from the **[UCI Maternal Health Risk Dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk)** (`low risk` vs. `elevated risk`, covering `446` patient instances after cleaning).

### 🏁 Held-Out Test Set Evaluation

| Performance Metric | Evaluation Score | Interpretation |
| :--- | :---: | :--- |
| 🎯 **Accuracy** | **`76.67%`** | Correctly classifies over three out of four held-out patients across both risk tiers |
| 📐 **Macro Precision** | **`77.78%`** | Balanced positive predictive precision averaged equally across both classes |
| 🔁 **Macro Recall** | **`76.18%`** | Average sensitivity across Low Risk and Elevated Risk cases without majority bias |
| ⚖️ **Macro F1-Score** | **`76.17%`** | Harmonic balance confirming steady binary performance across both target labels |
| 📉 **Log Loss** | **`0.5842`** | Measures probability calibration quality across predicted class likelihoods |

These metrics reflect the stronger binary separability achieved when `mid risk` and `high risk` are consolidated into a single **Elevated Risk** screening class. The full exploratory data analysis, preprocessing comparisons, and hyperparameter tuning workflow that produced this exported model are maintained separately outside this deployment repository, so this repo stays strictly focused on clean local inference, interactive UX, and LIME explainability.

---

## 📷 Screenshots & Live Demo

### 1. Interactive Assessment Interface
![Landing Interface](assets/home_ui.png)
*Clinical parameter entry form featuring a dark medical-cyan theme and two-column layout that groups all six physiological vital signs cleanly above the fold. Each numeric input enforces physiologically sensible minimum and maximum boundaries with helpful tooltip descriptions so users immediately understand the expected unit and range before running an analysis.*

### 2. Risk Prediction Output
![Prediction Output](assets/prediction_output.png)
*Dynamic risk classification card displaying the predicted binary tier (`LOW RISK` or `ELEVATED RISK`), headline model confidence percentage, and exact probability split between both classes. Immediately underneath the summary card, two dedicated Streamlit progress bars visualize the probability distribution so reviewers can judge prediction certainty at a glance.*

### 3. Local Explainability (LIME XAI Plot)
![LIME Explanation](assets/lime_explanation.png)
*LIME local explanation figure generated via `LimeTabularExplainer` showing how each transformed vital sign pushes the probability toward or away from the **Elevated Risk** class (label `1`). The static Matplotlib chart adds signed numeric annotations directly beside every bar with padded horizontal margins so positive and negative contributors stay legible without clipping.*

### 4. Feature Impact Weights
![Feature Impact Weights](assets/feature_impact_weights.png)
*Plain-text feature impact weight list rendered directly below the LIME visualization inside the Streamlit interface. Presenting each condition rule alongside its signed weight (`+` or `-` formatted to two decimal places) makes the local explanation quick to copy, quote in review notes, or inspect on smaller screens where chart text is narrower.*

### 🔗 Live Demo
Try the deployed application directly in your browser at **[maternal-health-risk-2-target-lime.streamlit.app](https://maternal-health-risk-2-target-lime.streamlit.app/)**. Because all inference and LIME computation run directly inside the Streamlit process, no external API backend, database connection, or personal API key is needed to evaluate custom patient vital signs. Adjust any of the six numeric inputs and submit the form to view both the binary risk card and all three local explanation views immediately.

---

## ⚙️ Architecture & Data Flow

### 🏗️ Engineering Overview
The application follows a **monolithic, in-process architecture** separating presentation from computation across two clean Python modules. `streamlit_app.py` owns page configuration, custom dark-mode CSS, the guided input form, dynamic risk cards, progress bars, and footer metadata, while `function.py` encapsulates model caching, DataFrame construction, prediction logic, and LIME attribution generation.

Heavy artifacts inside `2-Label-Maternal-Health-Risk-Model/` (`best_model_final.joblib` and `lime_training_data.npy`) are resolved dynamically via `Path(__file__).resolve().parent` so the app runs cleanly regardless of the caller's working directory. Wrapping `load_models()` in Streamlit's `@st.cache_resource` decorator guarantees the serialized pipeline and background matrix load only once per server session rather than repeating disk I/O on every form submission.

> ⚠️ **Important Note on LIME Target Orientation:** In `function.py`, `explainer.explain_instance(...)` explicitly sets `labels=(1,)`, meaning every LIME HTML view, Matplotlib chart, and feature-weight list is **always calculated with respect to the `elevated risk` class (label `1`)**, even when the model predicts `low risk`. Positive weights therefore indicate vitals pushing risk *toward* **Elevated Risk**, while negative weights indicate vitals pushing risk *away* from it.

### 🔄 End-to-End System Flowchart

```mermaid
flowchart TD
    A["User Input Form (6 Vital Signs)"] --> B["streamlit_app.py (UI Layer)"]
    B --> C["function.py (Inference & XAI Engine)"]
    C --> D["load_models() with @st.cache_resource"]
    C --> E["prepare_data() to Pandas DataFrame"]
    D --> F["best_model_final.joblib Pipeline"]
    E --> F
    F --> G["Yeo-Johnson PowerTransformer"]
    G --> H["AdaBoost Classifier"]
    E --> I["LimeTabularExplainer (label=1: Elevated Risk)"]
    D --> I
    H --> J["Binary Prediction & Class Probabilities"]
    I --> K["HTML Widget + Matplotlib Plot + Weight List"]
    J --> L["Render Streamlit Result Card & Progress Bars"]
    K --> L
```

---

## 🧩 Tech Stack

| Layer | Tool / Library | Role in This Repository |
| :--- | :--- | :--- |
| **Frontend UI** | Streamlit (`>=1.28.0`) | Guided clinical form, custom CSS cards, progress bars, and embedded HTML |
| **ML Pipeline** | `scikit-learn==1.6.1` | `Yeo-Johnson PowerTransformer` preprocessing and `AdaBoostClassifier` |
| **Data Processing** | Pandas, NumPy, SciPy | Single-row DataFrame construction and dense array validation for LIME |
| **Explainable AI** | LIME (`lime>=0.2.0.1`) | `LimeTabularExplainer` HTML, Matplotlib plot, and feature-weight list |
| **Serialization** | `joblib>=1.3.0` | Loads cached model pipeline alongside NumPy background matrix |
| **Unpickling Support** | `imbalanced-learn`, `catboost`, `xgboost` | Ensures environment compatibility when loading serialized training pipelines |

---

## 📁 Project Structure

```text
├── 2-Label-Maternal-Health-Risk-Model/
│   ├── best_model_final.joblib      # Serialized Yeo-Johnson + AdaBoost binary pipeline
│   └── lime_training_data.npy       # Preprocessed background matrix for LIME explanations
├── assets/
│   ├── home_ui.png                  # Clinical input form landing interface screenshot
│   ├── prediction_output.png        # Binary prediction card & probability bars screenshot
│   ├── lime_explanation.png         # Annotated LIME Matplotlib bar chart screenshot
│   └── feature_impact_weights.png   # Plain-text feature impact weight list screenshot
├── streamlit_app.py                 # Streamlit UI, custom styling, form, and error routing
├── function.py                      # Cached model loading, preprocessing, inference & LIME
├── requirements.txt                 # Python dependencies for local or cloud deployment
├── LICENSE                          # MIT License
└── README.md
```

---

## 💻 Installation & Reproduction Steps

### 📋 Prerequisites
* **Python 3.10 or newer** with `pip` installed locally. Using an isolated virtual environment is strongly recommended so `scikit-learn==1.6.1` matches the exact version used when `best_model_final.joblib` was serialized, preventing unexpected unpickling warnings or preprocessing behavior differences during local inference and LIME explanation generation.
* **No API keys or external services required.** Every model artifact (`best_model_final.joblib` and `lime_training_data.npy`) is included directly inside `2-Label-Maternal-Health-Risk-Model/`, so after installing dependencies you can test predictions and generate LIME plots completely offline without provisioning cloud credentials, databases, or a separate backend server.

### 🛠️ CLI Installation & Execution

#### 1. Clone the Repository
```bash
git clone https://github.com/viochris/maternal-health-risk-adaboost-lime.git
cd maternal-health-risk-adaboost-lime
```

#### 2. Create and Activate Virtual Environment
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

#### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. Run the Application
```bash
streamlit run streamlit_app.py
```
Once Streamlit starts, open the local URL printed in your terminal (typically `http://localhost:8501`), adjust the six vital-sign inputs inside the form, and click **Analyze Health Risk** to inspect the binary prediction card, probability bars, interactive LIME widget, annotated Matplotlib chart, and signed feature-weight list. Every subsequent submission reuses the cached model pipeline already held in memory for fast local turnaround.

---

## 💪 Strengths
* **Clean, zero-dependency user experience.** Because inference and LIME explanations execute strictly in-process with `@st.cache_resource`, reviewers can test the live dashboard instantaneously without waiting for external API servers to wake up, configuring environment variables, or hitting third-party API rate limits. That simplicity also lowers deployment friction for students and recruiters running the app locally.
* **Consistent multi-format explainability.** Rendering the exact same `label=1` (`elevated risk`) LIME explanation as an interactive HTML panel, a static annotated Matplotlib chart, and a plain-text weight list ensures users can understand which vital signs drove every prediction regardless of screen size or reading preference. Having both graphic and numeric summaries reduces misinterpretation during quick reviews.
* **Resilient path resolution and error routing.** Using `Path(__file__).resolve().parent` in `function.py` avoids working-directory crashes when loading serialized model files, while categorized exception handlers across both modules keep failures readable instead of leaking unhandled Python tracebacks into the clinical dashboard UI. Invalid states halt cleanly via `st.stop()` before misleading partial output can appear.
* **Focused binary screening clarity.** Collapsing `mid risk` and `high risk` into a single **Elevated Risk** alert yields higher held-out performance (**`76.67%` accuracy**, **`76.17%` macro F1**, **`0.5842` Log Loss**) than overlapping 3-class boundaries, giving a straightforward preliminary triage signal when deciding which profiles merit closer attention. Presenting both class probabilities prevents over-reliance on hard labels alone.

---

## ⚠️ System Limitations

### 🏗️ Architectural Limitations
* **Single-instance processing (`N=1`).** The interface accepts one patient record at a time through the interactive form and does not currently support batch CSV uploads or automated multi-patient scoring tables. Teams or reviewers wishing to evaluate dozens of cases sequentially must submit each vital-sign profile manually one by one.
* **Duplicate preprocessing between inference and explanation.** On each form submission, `streamlit_app.py` calls `prepare_data()` twice and runs preprocessing separately inside `predict()` and `explain()`. While negligible for a single patient row, sharing one preprocessed instance would make the request lifecycle cleaner and eliminate redundant computation.
* **Static local artifact storage.** Serialized files (`best_model_final.joblib` and `lime_training_data.npy`) live directly inside the Git repository without an external model registry, automated retraining job, or data-drift monitoring dashboard. Updating the classifier requires regenerating and committing both artifacts together manually.

### 🔬 Model & Domain Limitations
* **Reduced label granularity.** Collapsing `mid risk` and `high risk` into one `elevated risk` tier simplifies binary classification but prevents the app from distinguishing moderately elevated observations from acute, severe risk profiles. Users who need full 3-class granularity should review the companion [Maternal-Health-Risk-Model-Research](https://github.com/viochris/Maternal-Health-Risk-Model-Research) repository and its linked Streamlit/Gradio apps.
* **Conservative recall considerations.** On the binary test split, **Elevated Risk** exhibits slightly lower recall relative to precision, meaning a fraction of genuinely elevated-risk patients could be labeled as **Low Risk**. In real clinical triage, false negatives carry substantially higher stakes than false positives, so probability outputs should always be reviewed conservatively alongside full medical context.
* **Compact demographic scope.** The underlying model was trained on `446` cleaned patient instances sourced from the UCI Maternal Health Risk dataset rather than a large multi-hospital clinical cohort. Differences in regional demographics, baseline vital signs, nutrition, and clinical equipment mean external validation and local recalibration are mandatory before any real-world application.
* **No authentication or audit logging.** As a public portfolio demonstration, the application deliberately omits user authentication, role-based access controls, rate limiting, and persistent prediction logging. It must never be used to transmit, store, or process real identifiable patient health records in a clinical environment, and any real-world hospital adoption would require full security review and regulatory clearance first.

---

## 🚀 Future Work
* **Add batch CSV upload and downloadable reports** so reviewers can score multiple anonymized patient records in one pass and export predicted probabilities alongside summary flags without repeatedly filling in the single-patient form. Combining batch tables with optional row-level LIME drill-downs would make portfolio evaluation much faster.
* **Introduce optional 3-class mode toggle** allowing users to switch between this simplified binary `Low Risk` / `Elevated Risk` triage model and the companion 3-class `CatBoost` pipeline (`Low` / `Mid` / `High Risk`). Placing both formulations behind one interface would clearly illustrate the trade-off between higher binary accuracy and finer clinical tier separation.
* **Cache preprocessed features across steps** by returning or reusing the transformed patient array from `predict()` inside `explain()`. Removing the redundant `prepare_data()` call and isolating heavy LIME rendering behind an optional toggle would streamline code flow, keep state management cleaner, and noticeably lower per-submission CPU overhead on free cloud hosting tiers.
* **Cross-check LIME with TreeSHAP and threshold tuning** to verify explanation stability across randomized perturbations and explore lowering the decision threshold for **Elevated Risk** to boost recall on high-stakes screening cases. Adding calibration curves and Brier scores would further confirm how reliably displayed percentages reflect real outcome probabilities.
* **Add lightweight access controls and logging** before considering any deployment beyond public demonstration, including basic authentication, input validation audit trails, rate limiting, and anonymized error telemetry aligned with healthcare data privacy expectations. Putting structured observability around predictions would also help detect unusual input distributions or unexpected model drift over time.

---

## ✅ Conclusion

**Maternal Health Risk Predictor (Binary + LIME)** delivers a compact, transparent, and self-contained Explainable AI web application built with **Streamlit**, **AdaBoost (`Yeo-Johnson PowerTransformer`)**, and **LIME**. By pairing a `76.67%` accurate binary screening model (`0.5842` Log Loss) with three synchronized local explanation views anchored to `elevated risk`, the dashboard bridges raw tabular predictions and readable clinical context while staying honest about binary granularity, compact sample size, and educational-only scope.

---

## 📄 License

This project is licensed under the **MIT License**, which allows you to use, copy, modify, and share the code as long as the copyright notice and the license text are kept with it. The software is provided without any warranty. See the [LICENSE](LICENSE) file for the full terms, which are the authoritative version. The license covers the application code in this repository and does not confer separate rights over the external UCI dataset.

---
**Author:** [Silvio Christian Joe](https://github.com/viochris)

*"Making a maternal health risk prediction transparent, one local explanation at a time."*
