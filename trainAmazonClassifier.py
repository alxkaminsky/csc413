import torch

#use cuda for faster training if its available
if torch.cuda.is_available():
  device = "cuda"
else:
  device = "cpu"
print(f"training with {device}")

# ======= LOAD DATASET FROM KAGGLE ===================================

import numpy as np
import pandas as pd
import kagglehub
from sklearn.model_selection import train_test_split

# Download latest version
DatasetPath = kagglehub.dataset_download("kritanjalijain/amazon-reviews")
headers = ["polarity", "title", "text"]
classes = {0:"negative", 1:"positive"}
trainPath = DatasetPath + "/train.csv"
testPath = DatasetPath + "/test.csv"

#load training csv initial was 2000
trainingcsv = pd.read_csv(trainPath, names=headers).iloc[:300000]
#split training csv into training and validation sets
train_df, valid_df = train_test_split(
    trainingcsv,
    test_size=0.15, #training 85% ~ validation 15%
    stratify=trainingcsv["polarity"], #ensures even split between positive and negative reviews
    random_state=420, #splits by seed 69, 67, 420
)

#load test csv initial was 1000
test_df = pd.read_csv(testPath, names=headers)

from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import BertTokenizer
from torch.utils.data import dataloader

#load bert tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

def preprocessor(df, tokenizer):
    #our binary classification will output 0=neg 1=pos
    #while amazon uses 1=neg, 2=pos
    #so for simplicity, subtract 1 from each label to maintain the 0=neg, 1=pos convention throughout our architecture
    modifiedDF = df.assign(polarity=df["polarity"] - 1)

    #we also want to concatinate title with review
    modifiedDF["text"] = modifiedDF["title"].fillna("") + ": " + modifiedDF["text"].fillna("")


    #convert pandas dataframe into Dataset object
    dataset = Dataset.from_pandas(modifiedDF, preserve_index=False)

    #tokenizer takes a review and outputs 1.input_ids (tokenized data) and 2.attention_mask (specifies what indexes are words vs padding)
    # **HYPERPARAMETER**
    dataset = dataset.map(lambda data: tokenizer(data["text"], padding="max_length", max_length=256, truncation=True), batched=True)

    #speicfies what columns to return when indexing on this dataset
    return dataset.with_format(
        "torch",
        columns=["input_ids", "attention_mask", "polarity"],
    )

training_dataset = preprocessor(train_df, tokenizer)
validation_dataset = preprocessor(valid_df, tokenizer)
test_dataset = preprocessor(test_df, tokenizer)




#setup amazon sentiment classifier architecture
from transformers import AttentionInterface, AttentionMaskInterface, BertModel
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask

class AmazonSentimentClassifier(nn.Module):
  def __init__(self, sparseMethod, window, stride):
    super().__init__()
    # Load in the BERT's Encoder arcitecture + per-trained weights:
    # On a high level it runs 12 typical encoder layers that each contain:
    # (multi-headed attention -> add+norm) -> feedforward -> add+norm
    #
    # but we note that it also applys a pooling layer after these 12 layers.
    # which is not in typical encoder transformer.
    encoder_options = {}
    self.sparseMethod = sparseMethod
    encoder_options["attn_implementation"] = "flex_attention"
    encoder_options["attention_probs_dropout_prob"] = 0.0
    self.Encoder = BertModel.from_pretrained(
      "google-bert/bert-base-uncased",
      **encoder_options,
    )

    #we also save the hyperparameters necessary for the sparse methods
    self.window = window
    self.stride = stride

    #initialize binary classification head
    self.BinaryClassifierHead = nn.Linear(self.Encoder.config.hidden_size, 2)


  """
  - input_ids, attention_mask from the bert tokenizer
  """
  def forward(self, input_ids, attention_mask):
      #call bert encoder using sparse attention pattern of choice
      if(self.sparseMethod == "local"):
        batch, seqLen = input_ids.shape
        mask = apply_sparse_mask(attention_mask,sparse_mask(self.sparseMethod, self.window, self.stride, seqLen))
        final_mask = create_block_mask((lambda batch_idx, 
                                               head_idx, 
                                               query_idx, 
                                               key_idx: 
                                               mask[batch_idx, 0, query_idx, key_idx] == 0.0),
                                       B=batch,H=None, Q_LEN=seqLen, KV_LEN=seqLen, device=device, BLOCK_SIZE=32)
        EncoderResult = self.Encoder(input_ids=input_ids, attention_mask=final_mask)
      elif(self.sparseMethod == "strided"):
        EncoderResult = run_strided_attention_encoder(self.Encoder, input_ids, attention_mask, self.stride)
      else:
        EncoderResult = self.Encoder(input_ids=input_ids, attention_mask=attention_mask)      
      
      #take the embeddings located in the last hidden state from the transformer
      # and feed it into our binary classification head
      cls_vector = EncoderResult.last_hidden_state[:input_ids.size(0), 0, :] #total embedding is stored at index 0
      return self.BinaryClassifierHead(cls_vector) #returns 0=negative, 1=poitive
  

#function for sparse attention methods
def sparse_mask(method, window=16, stride=16, seq_len=256):
  #mask[i, j] = 1 means token i can attend to token j
  distance = (torch.arange(seq_len).unsqueeze(1) - torch.arange(seq_len).unsqueeze(0)).abs()
  if method == "local":
    mask = distance <= window
  elif method == "strided":#no longer using this branch as its incompatable with block masks
    mask = distance % stride == 0
  else:
    raise ValueError(f"unknown method: {method}")
  return mask.to(device)
def apply_sparse_mask(attention_mask, sparseAttentionMask):
  if sparseAttentionMask is None:
    return attention_mask
  #combine padding mask with sparse mask, then convert to the (batch, 1, seq, seq) format bert expects
  combined = attention_mask.unsqueeze(1) * sparseAttentionMask
  return torch.where(combined.bool(), 0.0, -1e9).unsqueeze(1)


def run_strided_attention_encoder(encoder, input_ids, attention_mask, stride):
  # We slice the input tokens, dividing them into strided attention groups
  # ex: for stride 3: 1.(1,4,7,10,...)  2.(2,5,8,11,...)  3.(3,6,9,12,...)
  # repeat this for rest of the tokens inbetween, and we concatenate each strided group as new input for bert encoder.
  newInput_ids = torch.cat([input_ids[:, offset::stride] for offset in range(stride)], dim=0)
  newattention_mask = torch.cat([attention_mask[:, offset::stride] for offset in range(stride)], dim=0)

  #fix positional encoding for this new ordering of tokens.
  batch_size, seq_len = input_ids.shape
  positions = torch.arange(seq_len, device=input_ids.device)
  new_positions = torch.stack([positions[offset::stride] for offset in range(stride)]).repeat_interleave(batch_size, dim=0)

  #apply block mask on 
  new_batch_size, new_seq_len = newInput_ids.shape
  final_mask = create_block_mask((lambda batch_idx, 
                                          head_idx, 
                                          query_idx, 
                                          key_idx: 
                                          newattention_mask[batch_idx, key_idx].bool()),
                                  B=new_batch_size,H=None, Q_LEN=new_seq_len, KV_LEN=new_seq_len, device=device, BLOCK_SIZE=32)


  #run encoder on this sparse division
  return encoder(input_ids=newInput_ids,attention_mask=final_mask,position_ids=new_positions)



import time
from datetime import datetime
import os
from pathlib import Path

#setup alogrithm for training our AmazonSentimentClassifier architecture
def test_model(amazonclassifier, test_dataset, batchsize):
  #used to test model at the end of training to test final accuracy.
  amazonclassifier.to(device)
  test_dataloader = DataLoader(test_dataset, batch_size=batchsize)

  #test current model on test dataset
  count = 0
  correct = 0
  amazonclassifier.eval() #puts model into eval mode: disables dropout for testing on validation set
  with torch.no_grad(): #stops keeping track of forward pass computations for this set as we are just testing
    for batch in test_dataloader:
      #move variables onto gpu if its available
      input_ids = batch["input_ids"].to(device)
      attention_mask = batch["attention_mask"].to(device)
      polarity = batch["polarity"].to(device)

      #make predictions and compare to the true label
      logits = amazonclassifier(input_ids, attention_mask)
      predictions = logits.argmax(dim=1)
      correct += (predictions == polarity).sum().item()
      count += polarity.size(0)
    print(f"(TEST DATASET) accuracy={(correct/count):.2f}")


def train(amazonclassifier, num_epochs, train_dataset, valid_dataset, batchsize):
  #add output path for exported model and logs to env variable 
  output_dir = Path(os.environ.get("CSC413_OUTPUT_DIR", "."))
  timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  filename = output_dir / f"amazon_sentiment_classifier_{timestamp}.pt"
  logfilename = output_dir / f"training_log_{timestamp}.txt"
  best_accuracy = -1.0
  lowest_loss = float("inf")
  best_checkpoint = output_dir / f"{timestamp}_best_model.pt"

  # write to a file as we will log relavent info during training
  with open(logfilename, "w") as f:
    print("beginning training")
    #fine tunes bert encoder and trains binary classification head simutaneously
    amazonclassifier.to(device)

    #prepare dataloaders for SGD
    train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=batchsize)
    valid_dataloader = DataLoader(valid_dataset, batch_size=batchsize)

    #we are using adamW for optimizer and Cross entropy as loss function for this experiment
    optimizerFunc = torch.optim.AdamW(amazonclassifier.parameters(), lr=2e-5)
    lossFunc = nn.CrossEntropyLoss()

    start = time.time()

    #now we run training loop
    total_batches = len(train_dataloader)
    last_val_seconds = None
    for epoch in range(num_epochs):
      epochtime = time.time()
      totalLoss = 0
      totalLossCount = 0
      # first run on training set to update weights
      amazonclassifier.train() #puts model into training mode: enables dropout for training
      for step, batch in enumerate(train_dataloader, start=1):
        #move variables onto gpu if its available
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        polarity = batch["polarity"].to(device)

        #zero out from previous state
        optimizerFunc.zero_grad()

        #predict on curr batch > compute new loss & add to total loss > backpropagate
        logits = amazonclassifier(input_ids,attention_mask)
        loss = lossFunc(logits, polarity)
        totalLoss += loss.item() * polarity.size(0)
        totalLossCount += polarity.size(0)
        loss.backward()

        #update weights
        optimizerFunc.step()

        #print estimated time remaining for current epoch
        #print every 1000 updates
        if step % 1000 == 0 or step == total_batches:
          seconds_per_batch = (time.time() - epochtime) / step
          remaining = seconds_per_batch * (total_batches - step)

          label = "training ETA"
          if last_val_seconds is not None:
            remaining += last_val_seconds
            label = "epoch ETA"

          print(
              f"Epoch {epoch + 1}/{num_epochs} | "
              f"Batch {step:,}/{total_batches:,} | "
              f"{label}: {remaining / 60:.1f} min",
              flush=True,
          )
      print(f"(TRAINING BATCH) curr epoch {epoch}: loss={(totalLoss/totalLossCount):.4f}")



      # then test these current weights on the validation set
      count = 0
      correct = 0
      amazonclassifier.eval() #puts model into eval mode: disables dropout for testing on validation set
      with torch.no_grad(): #stops keeping track of forward pass computations for this set as we are just testing
        for batch in valid_dataloader:
          #move variables onto gpu if its available
          input_ids = batch["input_ids"].to(device)
          attention_mask = batch["attention_mask"].to(device)
          polarity = batch["polarity"].to(device)

          #make predictions and compare to the true label
          logits = amazonclassifier(input_ids, attention_mask)
          predictions = logits.argmax(dim=1)
          correct += (predictions == polarity).sum().item()
          count += polarity.size(0)
      totalepochtime = time.time() - epochtime
      print(f"(VALIDATION BATCH): curr epoch {epoch}: accuracy={(correct/count):.4f} took: {totalepochtime / 60:.2f} minutes")
      f.write(f"(VALIDATION BATCH): curr epoch {epoch}: accuracy={(correct/count):.4f} took: {totalepochtime / 60:.2f} minutes\n")
      val_accuracy = correct / count
      train_loss = totalLoss/totalLossCount
      if val_accuracy > best_accuracy or (
          val_accuracy == best_accuracy and train_loss < lowest_loss):
            torch.save(amazonclassifier.state_dict(), best_checkpoint)
            best_accuracy = val_accuracy
            lowest_loss = train_loss
            print(f"Saved best checkpoint from epoch {epoch + 1}: {val_accuracy:.4%}")
            f.write(f"Saved best checkpoint from epoch {epoch + 1}: {val_accuracy:.4%}\n")
      
      

    totalTime = time.time() - start
    print(f"training took: {totalTime / 60:.2f} minutes.")


    f.write(f"{str(timestamp)} - training took {totalTime / 60:.2f} minutes.\n")
    if(amazonclassifier.sparseMethod == "local"):
      f.write(f"used window of: {amazonclassifier.window}\n")
    if(amazonclassifier.sparseMethod == "strided"):
      f.write(f"used stride of: {amazonclassifier.stride}\n")
    return best_checkpoint


#used for testing invidiaul reviews for fun
def predict_manually(model, review):
  tokenizedReview = tokenizer(review, padding="max_length", max_length=256, truncation=True,return_tensors="pt")

  input_id = tokenizedReview["input_ids"].to(device)
  attention_mask = tokenizedReview["attention_mask"].to(device)

  logits = model(input_id,attention_mask)
  print(classes[int(logits.argmax(dim=1).item())])


# ========= TRAIN MODEL WITH FULL-ATTENTION TRANSFORMER =========
"""
model = AmazonSentimentClassifier()
bestCheckpoint = train(model, 7, training_dataset, validation_dataset, 8)
model.load_state_dict(
    torch.load(bestCheckpoint, map_location="cpu", weights_only=True)
)

test_model(model, test_dataset, 8, None)
"""


# ========= TRAIN MODEL WITH strided-ATTENTION TRANSFORMER ==========
"""
//choose from either sparse method below:
//model = AmazonSentimentClassifier(sparseMethod = "local", window=8, stride=1)
//model = AmazonSentimentClassifier(sparseMethod = "strided", window=None, stride=2)

bestCheckpoint = train(model, 7, training_dataset, validation_dataset, 8)
model.load_state_dict(
    torch.load(bestCheckpoint, map_location="cpu", weights_only=True)
)

test_model(model, test_dataset, 8)
"""