
# GUIDE: Enhancing Gradient Inversion Attacks in Federated Learning with Denoising Models

[![arXiv](https://img.shields.io/badge/arXiv-2510.17621-b31b1b.svg)](https://arxiv.org/abs/2510.17621) 
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

---
## Citation
If you use this work in your research, cite our paper:

```bibtex
@misc{carletti2025guide,
      title={GUIDE: Enhancing Gradient Inversion Attacks in Federated Learning with Denoising Models}, 
      author={Vincenzo Carletti and Pasquale Foggia and Carlo Mazzocca and Giuseppe Parrella and Mario Vento},
      year={2025},
      eprint={2510.17621},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2510.17621}, 
}
```
---



## Abstract
Federated Learning (FL) enables collaborative training of Machine Learning (ML) models across multiple clients while preserving their privacy. Rather than sharing raw data, federated clients transmit locally computed updates to train the global model. Although this paradigm provides stronger privacy guarantees than centralized ML, client updates remain vulnerable to privacy leakage. Adversaries can exploit them to infer sensitive properties about the training data or even to reconstruct the original inputs via Gradient Inversion Attacks (GIAs). These attacks, operating under the honest-but-curious threat model, attempt to reconstruct training data by reversing intermediate updates using optimization-based techniques. Since these reconstructions often produce noisy approximations of the original inputs, specialized denoising models can enhance the quality of the recovered data.

This paper presents **Gradient Update Inversion with DEnoising (GUIDE)**, a novel methodology that leverages diffusion models as denoising tools to improve image reconstruction attacks in FL. GUIDE can be integrated into any GIA while maintaining the original threat model. We comprehensively evaluate our methodology across two state-of-the-art attacks that use different FL algorithms, models, and datasets. Experimental results demonstrate that GUIDE significantly enhances reconstruction quality under multiple metrics, achieving up to 46% higher perceptual similarity according to the DreamSim metric.

---

## Overview


### Attack Methodology
GUIDE integrates advanced denoising models into existing Gradient Inversion Attacks to refine the quality of reconstructed images. The core idea is to leverage diffusion-based denoising techniques to enhance privacy leakage assessments in FL.

![GUIDE Attack Overview](assets/example_method_attack.png)


### Key Features
- **Enhancement of GIAs:** GUIDE improves the quality of reconstructed images obtained through existing gradient inversion attacks.
- **Denoising via Diffusion Models:** A novel approach using diffusion-based denoising models to refine noisy reconstructions.
- **Generalizable to Different Attacks:** GUIDE can be applied to various FL settings and gradient inversion attacks without modifying the underlying attack methodology.
- **Evaluation on Multiple Metrics:** Performance improvements assessed using perceptual similarity metrics, including DreamSim.

---


## Repository Organization

This repository contains all the necessary code to reproduce the results presented in our paper. The structure is as follows:

```
GUIDE/
│── scenario1/    # Code for the first experimental scenario
│── scenario2/    # Code for the second experimental scenario
│── assets/       # Images and figures used in the documentation
│── LICENSE       # License details (GPL-3.0)
│── README.md     # This file
```


Each **scenario folder** contains the necessary scripts and instructions to execute the respective experimental setup.

---


## Pretrained Models

All pretrained models used in our experiments are available at the following link:
[GUIDE Pretrained Models](https://huggingface.co/gparrella12/guide_checkpoints/tree/main)

---


## Experimental Results

The effectiveness of GUIDE is demonstrated through multiple experimental setups. Below is an example showcasing different attacks performed on a batch of 256 images (224×224 resolution) using a VGG-16 model (Scenario 1).

![Example of different attacks](assets/example_attacks.png)

---


## How to Use

1. Clone this repository
2. Navigate to the desired attack scenario:
   ```bash
   cd scenario1  # or scenario2
   ```
3. Follow the instructions in the `README.md` file inside each scenario folder to execute the experiments.

---


## Conclusion

GUIDE represents a significant advancement in the field of Federated Learning security by enhancing the effectiveness of Gradient Inversion Attacks through denoising models. Our extensive evaluation demonstrates the potential of GUIDE in improving reconstructed image quality, underscoring the need for further research in this direction. We encourage researchers and practitioners to explore and build upon our methodology to further strengthen privacy-preserving techniques in FL.

For detailed instructions and support, please refer to the provided scripts and documentation.

---


## Acknowledgements

This project leverages contributions from the following repositories:

- **Cocktail Party Attack**: [GitHub](https://github.com/facebookresearch/cocktail_party_attack)
- **Reconstructing from Obfuscated Gradients**: [GitHub](https://github.com/KAI-YUE/rog)
- **Revitalizing Convolutional Networks for Image Restoration**: [GitHub](https://github.com/c-yn/ConvIR)
- **Image Restoration SDE**: [GitHub](https://github.com/Algolzw/image-restoration-sde)

---


## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**. For more details, see the [LICENSE](LICENSE) file.


## Contact & Support

For any questions, bug reports, or feature requests, please open an issue in this repository or contact us directly.

We appreciate your interest in GUIDE and look forward to contributions from the research community!

