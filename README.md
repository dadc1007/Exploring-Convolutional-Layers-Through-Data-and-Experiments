# Exploring-Convolutional-Layers-Through-Data-and-Experiments

---

## Problem Description

Explore why convolutional layers are effective for image data by comparing a non-convolutional baseline to a small CNN, and then running a controlled experiment on one convolutional design choice.

---

## Dataset Description

- **Dataset:** Sign Language MNIST (Kaggle, public)
- **Link:** https://www.kaggle.com/datasets/datamunge/sign-language-mnist
- **Format:** CSV files where each row is a label plus 784 pixel values (28x28 grayscale)
- **Classes:** 24 labels (label 9 is skipped in the original dataset)
- **Why CNN is appropriate:** The task is image-based and relies on local spatial patterns (edges, strokes, hand parts), which convolutional filters are designed to capture with weight sharing.

---

## Notebook Contents

The notebook [sign_mnist_eda.ipynb](sign_mnist_eda.ipynb) includes:

- Dataset exploration (size, class distribution, image shape, sample visualization)
- Preprocessing (reshape, normalize, label remap)
- Baseline dense model (Flatten + Dense)
- CNN design with explicit architectural reasoning
- Controlled experiment: kernel size 3x3 vs 5x5
- Interpretation and architectural reasoning
- SageMaker packaging and simulated inference (endpoint blocked by AWS Academy permissions)

---

## Architecture Diagram (CNN)

```
Input (28x28x1)
 -> Conv2D(32, 3x3) + ReLU
 -> MaxPool(2x2)
 -> Conv2D(64, 3x3) + ReLU
 -> MaxPool(2x2)
 -> Flatten
 -> Dense(64) + ReLU
 -> Dense(24) + Softmax
```

---

## Experimental Results (Summary)

The controlled experiment compares kernel sizes while holding other settings fixed. Quantitative metrics and a generated summary are printed in the notebook cells under the experiment section.

---

## Interpretation

- Convolution preserves spatial structure and captures local patterns, which improves generalization for visual tasks.
- The inductive bias is translation equivariance and local connectivity with shared weights.
- Convolution is less suitable for data without meaningful spatial locality (many tabular or symbolic tasks).

---

## Amazon SageMaker Deployment

**Note:** Real endpoint deployment is not possible in this environment due to AWS Academy permission restrictions. The workflow is documented, and inference is validated locally to mirror the endpoint behavior.

### Deployment Process

The trained CNN was prepared for **Amazon SageMaker** deployment. The following steps were completed in AWS Academy Learner Lab environment:

**Completed Deployment Steps:**

#### 1. Model Packaging

- Saved the trained CNN in native Keras format (`model.keras`)
- Stored preprocessing metadata (`metadata.json`) for input normalization, label remap, and class mapping
- Packaged both artifacts into `model.tar.gz`

#### 2. S3 Upload

- Manually uploaded `model.tar.gz` to S3 bucket
- Location: `s3://sagemaker-us-east-1-285614583481/sign-mnist/model.tar.gz`

#### 3. SageMaker Model Creation

- Created model in SageMaker Console
- Model Name: `Model-1770696852871`
- Container: TensorFlow (CPU)
- IAM Role: `LabRole`

#### 4. Endpoint Deployment Attempt

- **Deployment failed due to AWS Academy permissions**
- Error: `User is not authorized to perform: sagemaker:CreateEndpointConfig`
- Limitation: AWS Academy Learner Lab restricts endpoint creation for cost management

### Deployment Evidence

The following screenshots demonstrate the completed deployment steps within AWS Academy constraints:

#### 1. Model Artifacts in S3

_Model successfully uploaded to S3 bucket_

![S3 Upload Success](./deployment/screenshots/s3_model_upload.png)

**Details:**

- Bucket: `sagemaker-us-east-1-285614583481`
- Prefix: `sign-mnist/`
- File: `model.tar.gz`
- Status: ✅ Available

---

#### 2. SageMaker Model Registration

_Model registered in SageMaker with correct configuration_

![SageMaker Model Created](./deployment/screenshots/sagemaker_model.png)

**Configuration:**

- Model Name: `Model-1770696852871`
- Framework: TensorFlow (CPU)
- Hardware: CPU
- Model Data: `s3://sagemaker-us-east-1-285614583481/sign_mnist/model.tar.gz`
- Execution Role: `arn:aws:iam::285614583481:role/LabRole`

---

#### 3. Deployment Limitation

_Endpoint creation blocked by AWS Academy permissions_

![Permission Error](./deployment/screenshots/deployment_error.png)

**Error Details:**

```
Failed to deploy endpoint
User: arn:aws:sts::285614583481:assumed-role/LabRole/SageMaker
is not authorized to perform: sagemaker:CreateEndpointConfig
```

**Explanation:** AWS Academy Learner Lab environments have restricted permissions to prevent uncontrolled costs. Endpoint deployment requires elevated IAM permissions not available in educational accounts.

---

### Simulated Inference Example

The model was tested locally with the same inference logic used for deployment:

**Example (single image):**

```text
True label: 6 (G)
Predicted label: 6 (G)
Predicted probability: 1.0000
Latency: 240.13 ms
```

**Interpretation:** The model receives a normalized 28x28 grayscale image and outputs a probability for each class. The predicted label is the class with highest probability. Labels are numeric indices mapped to letters (dataset skips J).

---
