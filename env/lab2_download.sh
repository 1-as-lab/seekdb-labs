#!/bin/bash

echo "=== 下载 CLIP 权重 ==="
mkdir -p /home/student/seekdb-labs/models/clip-vit-b-32
cd /home/student/seekdb-labs/models/clip-vit-b-32
if [ ! -f ViT-B-32.pt ]; then
  curl -L --fail --progress-bar \
    https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt \
    -o ViT-B-32.pt
fi
ls -lh ViT-B-32.pt
sha256sum ViT-B-32.pt

echo "=== 下载宠物数据集 ==="
cd /home/student/seekdb-labs/lab2
mkdir -p data/oxford_pet_raw data/downloads
if [ ! -f data/downloads/images.tar.gz ]; then
  curl -L --fail --progress-bar https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz -o data/downloads/images.tar.gz
fi
if [ ! -f data/downloads/annotations.tar.gz ]; then
  curl -L --fail --progress-bar https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz -o data/downloads/annotations.tar.gz
fi
ls -lh data/downloads/

echo "=== 解压 ==="
tar -xzf data/downloads/images.tar.gz -C data/oxford_pet_raw
tar -xzf data/downloads/annotations.tar.gz -C data/oxford_pet_raw
find data/oxford_pet_raw/images -type f -name "*.jpg" | wc -l
wc -l data/oxford_pet_raw/annotations/trainval.txt data/oxford_pet_raw/annotations/test.txt
chown -R student:student /home/student/seekdb-labs

echo "DOWNLOAD_DONE"
