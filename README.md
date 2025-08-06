# my-ia-poc

# Introduction (Fr)

Ceci est un projet de POC de communication avec un LLM en Python. Ce projet pourait évoluer au fur à mesure.

Je tourne ce projet sous WSL avec une carte graphique RTX 4070 Super TI.


## Démarrage

D'abord, il faut avoir python3 d'installé, avec le paquet venv

```bash
python3 -m venv venv
```

Activer l'environnement virtuel

```bash
source venv/bin/activate
```


Connectez à HuggingFace avec votre token
```
huggingface-cli login
```