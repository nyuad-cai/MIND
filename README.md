# Modality-INformed Knowledge Distillation (MIND) Framework

This is the code repository for NeurIPS'24 submission #14447: 

## **MIND: Modality-Informed Knowledge Distillation Framework for Multimodal Clinical Prediction Tasks**

> **Abstract**: Multimodal learning leverages information across modalities to learn better feature representations for improved performance in fusion-based tasks. However, multimodal datasets, especially in medical settings, are typically smaller in size than their unimodal counterparts, which typically impedes the performance of multimodal models. The increase innumber of modalities is often associated with an overall increase in the size of the multimodal network, which may be undesirable in medical use-cases. Alternatively, utilizing smaller unimodal encoders may lead to sub-optimal performance, especially in dealing with high-dimensional clinical data. In this paper, we propose the Modality-INformed Knowledge Distillation (MIND) framework, a multimodal model compression framework based on knowledge distillation that transfers knowledge from ensembles of pre-trained deep neural networks of varying sizes into a smaller multimodal student. The teacher models consist of unimodal networks, allowing the student to learn diverse representations. MIND involves transforming single-head joint fusion models into multi-head models, thereby enabling the utilization of the unimodal encoders in case of missing modalities. As a result, MIND generates an optimized multimodal model, enhancing both multimodal and unimodal predictions. It can also be leveraged to balance multimodal learning during training. We evaluate MIND on binary classification and multi-label clinical prediction tasks using clinical time series data and chest X-ray images extracted from publicly available datasets. The experimental results demonstrate that MIND improves the performance of the smaller multimodal network for both tasks with respect to several state-of-the-art baselines.

---

## Reproducibility

In this repository, we provide all files needed to reproduce our results and successfully execute the MIND framework. Since we use the MedFuse multimodal network as the baseline architecture, the base code of MedFuse is a prerequisite to replicate our code. For detailed instructions, refer to the [MedFuse repository](https://github.com/nyuad-cai/MedFuse/tree/main) for detailed instructions.

To reproduce our results for each task, please replace specific files in the MedFuse original repository with the files provided in this repository. Keep all other files as provided by the MedFuse authors. To facilitate this process, we have maintained the same folder structure within each task folder (CCP refers to the clinical conditions prediction task and IHM refers to the in-hospital mortality prediction task). Simply navigate to the specific folders (e.g., datasets, models, trainers) and replace the corresponding files. If a file is not inside a specific folder, add it to the main directory (i.e., resnet10.py).

For reproducibility and easy testing of the MIND framework, we provide pretrained MedFuse fusion models, as well as vision and time-series encoders. This enables immediate execution of our framework using MedFuse code. To load the models correctly, download the pretrained models from [HERE](https://drive.google.com/drive/folders/1V9KujSZ2mzwQQ_7wwCKVF3Vrzw_LJjjE?usp=sharing) and add them to the pretrained_teachers folder (currently empty). This ensures the models load without errors. If you prefer another path or place the models in a different location, please update the paths for all pretrained weights (`pth.tar` files) in the `fusion_trainer.py` file. All paths are referenced using the variable name `self.state_pathX`, where X is an integer ranging from 1 to 9.

---

## Code customization

The **MIND** framework is implemented in the `fusion_trainer.py` file. We have added several helper functions to load the models used in the ensembles, with most of the new code found in the `__init__` and `train_epoch` methods. Any other modifications were made for logging or plotting purposes and are not essential to the **MIND** framework. All added code is distinguished from the original MedFuse code using long hashtag lines (e.g., ###################) and comments.

The **MIND** framework allows for any ensemble size or weighting parameters, making it fully customizable. To add another instance of pretrained models, simply include it in the ensemble list in the `__init__` method. To adjust the weights, modify the weight parameters in the `__init__` method.

All other MedFuse code and scripts should be used as provided by the MedFuse creators, following their detailed instructions: [MedFuse repository](https://github.com/nyuad-cai/MedFuse/tree/main).

---
