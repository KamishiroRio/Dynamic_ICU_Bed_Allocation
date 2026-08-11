# 🏥 Dynamic ICU Bed Allocation via ED Risk Prediction

> **Note:** This repository contains the source code for the NTU Machine Learning Final Project. 
> My primary contributions to this framework include **formulating the Stage 2 ICU simulation model, designing the experimental methodology using Batch Random Search, and drafting the initial research manuscript**.
>
> 📄 **[Click here to read the Full Research Paper](./Dynamic_ICU_Bed_Allocation_Paper.pdf)**
>
> 📄 **[Click here to view the presentation slides](./Dynamic_ICU_Bed_Allocation.pdf)**

## 📌 Overview
Efficient management of intensive care unit (ICU) resources is a critical challenge. This project bridges predictive modeling and operational decision support. We proposed a two-stage data-driven framework that integrates patient-level risk prediction with hospital-level resource optimization to dynamically adjust ICU admission thresholds.

## 🚀 Two-Stage Framework

### Stage 1: Patient-Level Decision Model
- Utilized PubMed BERT to classify patients into a refined 4-class deterioration outcome (Direct ICU, Hidden Critical, Stable Ward, Rapid Demise) based on EHR data at ED arrival.
- **Result:** Reached a robust Validation AUROC of 0.9289, proving the reliability of the risk scores.

### Stage 2: ICU Simulation & Optimization (My Core Focus)
- Built a simulation environment modeling real-world constraints: ICU occupancy, arrival patterns, and waiting queue dynamics.
- Implemented **Black-Box Optimization (Batch Random Search)** to learn dynamic admission thresholds for every hour.
- The loss function dynamically balances three competing clinical goals: Occupancy Stability (targeting 60-75%), Minimizing Overflow, and Minimizing Wait Times for high-risk patients.

## 📊 Key Impact
Compared to standard static threshold policies, our dynamic policy achieved:
- **~50% Reduction in Overflow Events:** Reduced average overflow beds from 16.2 to 7.9 under constrained capacity (C=25).
- **Adaptive Reactivity:** Thresholds automatically tighten when beds are full but drop immediately to prioritize extreme-risk patients.

---

## 🛠️ Developer Guide (How to Run)

### Initial Environment Setup
1. Create venv: `python -m venv .venv`
2. Activate venv: `source .venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`

### File Structure
- `src/`: Main source code (`main.py`, `bert_models.py`, `datamodule.py`, etc.)
- `dataset/`: Contains `hosp/` (transfers, admissions) and `note/` (discharge summaries).
- `requirements.txt`: Project dependencies.

### Data Preparation
Navigate into `src/utils/` and run the `create_pr_data_csv` function in `data_utils.py`. This generates `train.csv`, `val.csv`, and `test.csv` under the `dataset/pr/` directory.

### Training & Testing
Navigate into `src/` before running the following commands:
- **Training:** `python main.py fit --config config.yaml`
- **Testing:** `python main.py test --ckpt_path "../checkpoint/model_best.ckpt" --config config.yaml`