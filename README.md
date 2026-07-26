# Structured Dynamics from Video — bounded reproduction

This repository contains a fresh, from-scratch reproduction of selected claims
from **Self-Supervised Learning of Structured Dynamics from Videos**
([arXiv:2607.21576](https://arxiv.org/abs/2607.21576)).

The experiment code creates a fixed, balanced Kubric motion corpus, caches
frozen DINOv2-B/14-with-registers features, trains structured and unstructured
motion-token models, and evaluates every representation with the same held-out
linear-probe protocol. Reader-facing results will be added to this landing page
after the fresh Kubernetes runs complete.
