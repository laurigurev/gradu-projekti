# gradu-projekti
Evaluates models and their adversarial vulnerability. Models were created based on the suggestions in the [thesis](https://urn.fi/URN:NBN:fi-fe2025062473298). All models share the same base (Wide Residual Network configured into the form WRN-6-4). Final classifying MLP layer gets replaced with an appropriate thematic block. 

Dataset is ImageNet32x32 retrieved from the site. Main packages used were Pytorch, Tensorboard and Adversarial-Robustness-Toolbox.
