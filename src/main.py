
from lightning.pytorch.cli import LightningCLI
from bert_models import BertClassificationModel
from datamodule import MIMICClassificationDataModule

def main():
    LightningCLI(
        BertClassificationModel(num_classes=4),
        MIMICClassificationDataModule,
        save_config_callback=None,   # optional
    )

if __name__ == "__main__":
    main()
    

