# Image retrieval

Finds the images of the same class (product, species, place) as a query image. The model is Proxy-Anchor (Kim et al.,
*Proxy Anchor Loss for Deep Metric Learning*, CVPR 2020): a ResNet, average + max pooling and one linear layer give an
embedding of length 1; training pulls it towards the proxy of its class. A [task kit](task-kits.md).

| File | Role |
|---|---|
| [`cvlib/kits/retrieval.py`](../../../cvlib/kits/retrieval.py) | `RetrievalKit`, `ProxyAnchorLoss`, `ranking_metrics` |
| [`cvlib/modules/embed.py`](../../../cvlib/modules/embed.py) | `EmbeddingHead` (pooling `avg`, `max`, `avg+max` or `gem`) |
| [`proxy_anchor_r50_cub.yaml`](../../../configs/recipes/proxy_anchor_r50_cub.yaml) | CUB-200-2011, ResNet-50, 512-D |
| [`resnet18_embed_synthetic_smoke.yaml`](../../../configs/recipes/resnet18_embed_synthetic_smoke.yaml) | CPU smoke run |

## Data

A classification set: a file with one class per image, or a folder per class (`data.train.root`). A **classification
project** can train it from its dataset page. The validation classes may be other ones than the training classes, as in
the usual CUB-200, Cars-196 and SOP protocol.

`data.gallery` (same form as `data.val`) is an optional set to search. Without it, every validation image is searched
among the other validation images.

## Metrics

`R@1`, `R@2`, `R@4`, `R@8`: share of queries with an image of their class among the K nearest; `R@1` picks `best.pt`.
`mAP`: mean average precision over the whole ranking. A query without a partner is left out (`left_out` in the report).

## Search

```bash
cvlib predict configs/recipes/proxy_anchor_r50_cub.yaml query.jpg --weights runs/cub/best.pt --output nearest.jpg \
  --set data.gallery.root=/data/products
```

The output lists the ten nearest images and shows the first five. On the **Inference** page, put the images to search
into *Recipe overrides* (`data.gallery.root=/data/products`). The embeddings of the gallery are kept while the model is
loaded; each `cvlib predict` computes them again.

## Settings and limits

- `optim.group_lr_mult.criterion` sets the learning rate of the proxies relative to the model (100 in the paper).
- The paper warms up the new layers with a frozen backbone for the first epoch; this is not implemented.
- The search is exact and in memory. There is no index on disk.
