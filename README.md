## How to initial dev env
- create venv with `python -m venv .venv` 
- `source .venv/bin/activate`
- `pip install -r requirements.txt`

## Train model
python main.py fit --config config.yaml

# File structure:
## Structure

- ml-final/
  - src/
    - utils/
        - data_utils.py
        - mimic_utils.py
    - main.py
    - bert_models.py
    - datamodule.py
    - custom_metrics.py
  - dataset/
    - ed/
    - hosp/
        - transfers.csv.gz
    - note/
        - discharge.csv
  - requirements.txt


## To create csv file for training:
- go into src/utils/data_utils
- run `create_pr_data_csv` function in `data_utils.py`

utils/data_utils.py contains the scripts to pre-process MIMIC-IV into the task specific datasets.
bert_models.py contains the trainable BERT models for each task.
datamodule.py contains the data loading pipeline.
Execute main.py to train.

## hosp/admissions tabl cols

'subject_id', 'admittime', 'dischtime', 'deathtime', 'admission_type', 'admit_provider_id', 'admission_location', 'discharge_location', 'insurance', 'language', 'marital_status', 'race', 'edregtime', 'edouttime', 'hospital_expire_flag'
