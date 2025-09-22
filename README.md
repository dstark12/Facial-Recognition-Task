# Siamese vs Triplet CNNs in Facial Recognition

**Authors:** Dustin Stark & Victor Vasquez  

This project explores deep metric learning for face verification, comparing **Siamese Networks** and **Triplet Networks** under identical experimental conditions. Both pipelines leverage a fine-tuned **ResNet50 backbone** and are evaluated on accuracy, False Acceptance Rate (FAR), and False Rejection Rate (FRR).

---

## 📌 Problem Statement

Traditional face recognition relied on:
- Hand-crafted feature extraction → feature vector  
- Distance computation with a fixed threshold  

Modern approach:
- Train a neural network to embed faces in a feature space  
- Pull same faces closer, push different faces apart  
- Verify using embedding distances  

**Task:** Given two face images, decide if they belong to the same person.

---

## 🎯 Goals
- Implement and compare:
  - **Siamese Network** (contrastive loss)  
  - **Triplet Network** (triplet loss)  
- Use **ResNet50 backbone** pretrained on FaceScrub  
- Evaluate under identical splits and hyperparameters  

---

## 📂 Datasets
- **FaceScrub**  
  - 43,000 labeled images of 530 actors  
  - Used to fine-tune ResNet50 backbone  

- **Labeled Faces in the Wild (LFW)**  
  - 13,000+ labeled images  
  - Used to train and evaluate Siamese & Triplet models  
  - People with only 1 image were removed  

---

## ⚙️ Methods

### Backbone: ResNet50
- 50-layer CNN  
- Pretrained & fine-tuned on FaceScrub  
- Backbone outputs **2048-d embeddings**  

### Networks
- **Siamese:**  
  - Two identical CNNs  
  - Contrastive loss on embedding distances  

- **Triplet:**  
  - Three identical CNNs (anchor, positive, negative)  
  - Triplet loss with margin  

### Data Augmentation
- Random resize & crop  
- Horizontal flips (p=0.5)  
- Color jitter (brightness, contrast, hue, saturation)  
- Small rotations (±10°)  
- Normalization (ImageNet mean/std)  

---

## 🏋️ Training
- Dataset: LFW (after preprocessing)  
- Freezing early layers, training **layer4 + dropout head**  
- Hyperparameter sweeps:
  - Learning rates: `1e-4`, `1e-5`  
  - Margins: `0.2`, `0.5`  
  - Dropout: `0`, `0.5`  
- Epochs: 10  

---

## 📊 Results & Analysis

- **Siamese Network**  
  - Best performance with baseline (no dropout)  
  - Dropout hurt performance (unstable embedding distances)  
  - Tended to overfit  

- **Triplet Network**  
  - Best performance with dropout (good generalization)  
  - Needed more epochs to converge  
  - Superior under regularization  

### Key Takeaways
- **Triplet loss > Contrastive loss** for robustness  
- **Siamese**: Higher accuracy on pairs, but sensitive to parameters  
- **Triplet**: Slower convergence, but more consistent and generalizable  

---

## 📈 Metrics Evaluated
- Loss (train/val)  
- Accuracy  
- FAR (False Acceptance Rate)  
- FRR (False Rejection Rate)  
- AUC  

---

## 🚧 Challenges
- Limited GPU resources (Colab) → long training times  
- Dataset issues:
  - Few unique identities  
  - Some individuals with only 1 image  

---

## 🔮 Future Work
- Train longer for Triplet convergence  
- Explore larger, more diverse datasets  
- Investigate hybrid contrastive-triplet approaches  

---

## ❓ Questions
For inquiries, reach out to the authors.  
