<a name="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]

[![Logo][logo]][logo-url]

# CrystalVision

This is a machine learning project aimed at learning Final Fantasy Trading Card Game.

### Classification 
Classifying card(s) images(s) based on their attributes -- such as card name, element, rarity, and abilities. The goal is to create a model that can accurately predict the card's unique identifier ("Code") given its features.

#### Dataset

A collection of Final Fantasy Trading Card Game cards images can obtained from [Square Enix's official website](https://fftcg.square-enix-games.com/na). The dataset includes card name, element, rarity, type, power, and abilities.

#### Approach

The approach used for this project is supervised learning, specifically classification. The dataset is split into training and testing sets. The model is trained on the training set and evaluated on the testing set. Once a model has finished being fit and saved, it is then tested against real-world hand-pick images from the internet that have unaccounted attributes such as, it is foil, in a different language, or has some border.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### LLM
Using RAG LLM lang chains to help players (and agents) better understand how to play the game or interaction of rules

#### Dataset

Various resources can be used. [FFTCG's Offical FAQs](https://fftcg.square-enix-games.com/en/play-article/faq) is a great starting point.

#### Approach

Creating a well formed vectore store and langchain form a great contextual basis. One practical use case is to create a discord bot. From here would could expand its capabilities and further understand undocumented game lingo.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


## Dependencies

![python-shield]

This project is implemented using Python 3.12.

![tf-shield]
![torch-shield]
![keras-shield]
![np-shield]
![pd-shield]
![skl-shield]
![sci-shield]
![lang-shield]
![docker-shield]

All libraries used are included in the `pyproject.toml`, grouped by purpose (`base`, `ml`, `torch`, `simulation`, `detection`, `lang`, `finetune`, `discord`, `onnx`, ...). Install the groups you need:

```bash
poetry install --with base,ml,torch,dev
```

The Keras backend is selected with `KERAS_BACKEND` (`torch` or `tensorflow`; torch is the better supported path).


Moreover, the sequential model were originally created with the Nvidia GeForce GTX 980 GPU and Intel Core i7-5960X CPU. Therefore the complexity of the models is further constrained by allowable training time and gpu memory. Recently this constraint is laxed by using a RTX 4090.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Usage

Common entry points (run from the repository root):

| Task | Command |
| --- | --- |
| Download card data and images | `python -m crystalvision.gather_assets -f ./data/testmodels.json` |
| Tune a classification model | `python -m crystalvision.models.elements` (also `card_type`, `costs`, `icons`, `power`, `multioutput`) |
| Build an ensemble | `python -m crystalvision.create_ensemble` |
| Train detection/segmentation | `python -m crystalvision.detection.train --task detect` |
| Run detection | `python -m crystalvision.detection.detect --help` |
| Watch the RAG corpus | `poetry run watchdog` |
| Run the Discord bot | `python -m crystalvision.discordbot` |
| Simulate a game | `python -m crystalvision.simulate 2016_FFVII 2016_FFX` (add `--human` or `--pygame`; see below) |

The card images, trained models and card API JSON are not committed (`data/` is gitignored); `gather_assets` rebuilds them. Tests that need that local data are skipped when it is absent.

### Simulation

A basic 1v1 FFTCG engine is in place (turn phases, CP, combat, damage, field limits and loss conditions); card-specific effects are still pending. See [docs/simulation.md](docs/simulation.md) for the component assessment, rules scope and next steps.

Learning experiments on the engine: the Phase 0 linear-Q baseline against RandomAgent ([docs/phase0-linear-q.md](docs/phase0-linear-q.md)) and Phase 1 pre-training with card features and reveal modes ([docs/phase1-pretraining.md](docs/phase1-pretraining.md)).

<p align="right">(<a href="#readme-top">back to top</a>)</p>


## Conclusion

This project demonstrates the feasibility of using machine learning to classify Final Fantasy Trading Card Game cards based on their attributes. Future work could involve expanding the dataset to include more cards and features, exploring other classification algorithms, and (multi)object detection.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- MARKDOWN LINKS & IMAGES -->
<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->
[contributors-shield]: https://img.shields.io/github/contributors/Acbarakat/CrystalVision.svg?style=for-the-badge
[contributors-url]: https://github.com/Acbarakat/CrystalVision/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/Acbarakat/CrystalVision.svg?style=for-the-badge
[forks-url]: https://github.com/Acbarakat/CrystalVision/network/members
[stars-shield]: https://img.shields.io/github/stars/Acbarakat/CrystalVision.svg?style=for-the-badge
[stars-url]: https://github.com/Acbarakat/CrystalVision/stargazers
[issues-shield]: https://img.shields.io/github/issues/Acbarakat/CrystalVision.svg?style=for-the-badge
[issues-url]: https://github.com/Acbarakat/CrystalVision/issues
[license-shield]: https://img.shields.io/github/license/Acbarakat/CrystalVision.svg?style=for-the-badge
[license-url]: https://github.com/Acbarakat/CrystalVision/blob/main/LICENSE.md
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://www.linkedin.com/in/allonte-barakat/
[python-shield]: https://img.shields.io/badge/Python-FFD43B?style=for-the-badge&logo=python&logoColor=blue
[tf-shield]: https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white
[keras-shield]: https://img.shields.io/badge/Keras-FF0000?style=for-the-badge&logo=keras&logoColor=white
[np-shield]: https://img.shields.io/badge/Numpy-777BB4?style=for-the-badge&logo=numpy&logoColor=white
[pd-shield]: https://img.shields.io/badge/Pandas-2C2D72?style=for-the-badge&logo=pandas&logoColor=white
[skl-shield]: https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white
[sci-shield]: https://img.shields.io/badge/SciPy-654FF0?style=for-the-badge&logo=SciPy&logoColor=white
[lang-shield]: https://img.shields.io/badge/langchain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white
[torch-shield]: https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white
[docker-shield]: https://img.shields.io/badge/Docker-2CA5E0?style=for-the-badge&logo=docker&logoColor=white
[logo]: https://repository-images.githubusercontent.com/616501925/3051c914-b18a-42ab-96e1-96d6fb7e2b81
[logo-url]: https://github.com/Acbarakat/CrystalVision
