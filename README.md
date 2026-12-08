## Full vs Sparse Attention Transformers for Amazon Review Sentiment Analysis

Refer to trainAmazonClassifier.py for the implementation of this project.

This project fine-tunes a BERT encoder with a binary classification head on the Amazon review dataset to perform sentiment analysis.
It also experiments with local and strided attention patterns. All three models are benchmarked on test set accuracy
and training time.

## Model Architecture

![Amazon sentiment classifier architecture](images/arc-diagram.png)

## Attention Variants

![Full, local, and strided attention patterns](images/attn-variations-diagram.png)

To summarize, the forward pass of our architecture generally works as follows:
First, the appropriate sparse pattern (if one is used) is applied to the attention mask of the tokenized input.

Then, the input is fed into the transformer encoder (BERT), which does the following:
First, the BERT encoder uses an embedding block to translate the token IDs from the input.
Then, it passes them through 12 'BERT layers', each consisting of ((multi-headed attention -> add+norm) -> feed-forward -> add+norm).
Finally, it applies a pooling layer to the output of these 12 layers.

Then, we feed this into our binary classifier head, which returns positive or negative.

Below is a more technical, in-depth tree representation of our model, which describes each layer and its parameters:

```text
AmazonSentimentClassifier(
  (Encoder): BertModel(
    (embeddings): BertEmbeddings(
      (word_embeddings): Embedding(30522, 768, padding_idx=0)
      (position_embeddings): Embedding(512, 768)
      (token_type_embeddings): Embedding(2, 768)
      (LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True)
      (dropout): Dropout(p=0.1, inplace=False)
    )
    (encoder): BertEncoder(
      (layer): ModuleList(
        (0-11): 12 x BertLayer(
          (attention): BertAttention(
            (self): BertSelfAttention(
              (query): Linear(in_features=768, out_features=768, bias=True)
              (key): Linear(in_features=768, out_features=768, bias=True)
              (value): Linear(in_features=768, out_features=768, bias=True)
              (dropout): Dropout(p=0.1, inplace=False)
            )
            (output): BertSelfOutput(
              (dense): Linear(in_features=768, out_features=768, bias=True)
              (LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True)
              (dropout): Dropout(p=0.1, inplace=False)
            )
          )
          (intermediate): BertIntermediate(
            (dense): Linear(in_features=768, out_features=3072, bias=True)
            (intermediate_act_fn): GELUActivation()
          )
          (output): BertOutput(
            (dense): Linear(in_features=3072, out_features=768, bias=True)
            (LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True)
            (dropout): Dropout(p=0.1, inplace=False)
          )
        )
      )
    )
    (pooler): BertPooler(
      (dense): Linear(in_features=768, out_features=768, bias=True)
      (activation): Tanh()
    )
  )
  (BinaryClassifierHead): Linear(in_features=768, out_features=2, bias=True)
)
```

Parameter counts, based on the in_features and out_features above:

For BertSelfAttention:
(query): Linear(in_features=768, out_features=768, bias=True) = 768 \* 768 + 768 = 590592
(key): Linear(in_features=768, out_features=768, bias=True) = 768 \* 768 + 768 = 590592
(value): Linear(in_features=768, out_features=768, bias=True) = 768 \* 768 + 768 = 590592
= 590592 + 590592 + 590592 = 1771776

For BertSelfOutput:
Linear(in_features=768, out_features=768, bias=True) = 768 \* 768 + 768 = 590592
LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True) = 768 + 768 = 1536 (one weight and one bias per feature)

For BertIntermediate:
(dense): Linear(in_features=768, out_features=3072, bias=True) = (768 \* 3072) + 3072 = 2362368

For BertOutput:
(dense): Linear(in_features=3072, out_features=768, bias=True) = (3072 \* 768) + 768 = 2360064
(LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True) = 768 + 768 = 1536

This was for one BERT layer. Summing these values gives 1771776 + 590592 + 1536 + 2362368 + 2360064 + 1536 = 7087872.
The BERT encoder has 12 BERT layers, giving 12 \* 7087872 = 85054464.

Then, it also applies a pooling layer:
For BertPooler:
Linear(in_features=768, out_features=768, bias=True) = 768 \* 768 + 768 = 590592

And for our binary classifier:
(768 \* 2) + 2 = 1538

Together, this sums to 85054464 + 590592 + 1538 = 85646594.

Additionally, the BERT encoder trains the following embedding parameters, which encode the tokenizer's output:
(word_embeddings): Embedding(30522, 768, padding_idx=0) = 30522 \* 768 = 23440896
(position_embeddings): Embedding(512, 768) = 512 \* 768 = 393216
(token_type_embeddings): Embedding(2, 768) = 2 \* 768 = 1536
(LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True) = 768 + 768 = 1536 (one weight and one bias per feature)

Altogether, this sums to 85646594 + 23440896 + 393216 + 1536 + 1536 = 109483778 parameters for the whole architecture.

Below is how the model performs on two actual examples from the test set, one successful and one unsuccessful.
All three models produced the same outputs for these reviews:
Successful:
review: 'Great CD: My lovely Pat has one of the GREAT voices of her generation. I have listened to this CD for YEARS and I still LOVE IT.
When I'm in a good mood it makes me feel better. A bad mood just evaporates like sugar in the rain. This CD just oozes LIFE.
Vocals are jusat STUUNNING and lyrics just kill. One of life's hidden gems. This is a desert isle CD in my book. Why she never
made it big is just beyond me. Everytime I play this, no matter black, white, young, old, male, female EVERYBODY says one thing
"Who was that singing ?"'
expected: "positive", output: "positive"
Unsuccessful:
review: 'Great Beginning...poor ending: Parricia Corwell, Cruel & Unusual was breathtaking in the beginning! Her relation to her
family, her dedication to her work exeptional. However, this story began to get boring towards the end...the ending, not too great.'
expected: "positive", output: "negative"

## Data:

For this study, we used the Amazon Review Polarity dataset constructed by Zhang et al. [2015], obtained from Kaggle.
The Amazon Review Polarity dataset provides millions of real reviews scraped from Amazon, structured into three columns: title,
text, and polarity. Given the five-star structure of Amazon reviews, this dataset maps the star
ratings to binary sentiment labels. Reviews below three stars are labeled as negative, reviews above three stars are labeled as positive,
and three-star reviews are discarded. As it stands, the data has even representation between classes (50/50 split), as well as nearly
identical average review lengths for both classes.
For the preprocessing layer, we applied only basic data organization to our dataset, such as removing null values, changing the polarity labels from (1, 2) to (0, 1), and concatenating each title with its review. After observing samples of our data, we agreed that it would not require any complex algorithms to clean it, and given the size of this dataset, we believed that synthetic data from data augmentation would not be necessary. Preprocessing finishes by applying the tokenizer provided by BERT to tokenize the dataset so that it is ready to be fed into the BERT encoder.
The dataset comes with a train set (3.6 million rows) and a test set (400,000 rows). We tested with various amounts of training data and noticed
that beyond about 300,000 training points, the accuracy gain was minimal. Thus, for the sake of time, we used only 300,000 data points for training
in total. We used train_test_split from sklearn.model_selection to perform a stratified random split of these 300,000 training
points into training and validation sets (85%/15%, respectively), which also maintains the ratio of positive to negative reviews across the two sets.

## Training:

![Validation accuracy training curves](images/best_training_curves.png)
The graphs above show the validation accuracy training curves for the hyperparameters that produced the best results.
More specifically:

1. The full attention transformer with the best accuracy
2. The local attention transformer with the largest decrease in training time while maintaining decent accuracy
3. The strided attention transformer with the largest decrease in training time while maintaining decent accuracy

The logs for all training runs mentioned in our final report, along with the exported weights for each model, can be found in /training-results.

Hyperparameter tuning:

General hyperparameters:
Number of epochs: starting with the full attention model, we retrained on multiple samples of data and noticed that the accuracy typically converged
after 3 epochs. Thus, to allow for any unexpected gains, we trained the rest of the models for 7 epochs.
Learning rate: we used the optimizer (AdamW) and learning rate (2e-5) recommended in the BERT documentation.
Batch size: given our limited resources, we tried to keep it low; we tested a few values and found that 8 worked well for us.
Sequence length: given our data, we found that the majority of reviews were shorter than 256 tokens. Thus, we chose 256 as our sequence length,
as we tried to keep this parameter low given our limited resources.

Sparse attention hyperparameters:
Local window radius: we started with a reasonably small window radius of 3 and retrained with progressively larger radii
until we could confirm a pattern.
Stride length: similarly, we started with the smallest stride of 1 and retrained with increasing strides until the accuracy dropped off sharply.

## Results:

We evaluated each model on test set accuracy and total training time.
Note that we used the checkpoint with the best validation accuracy from each training run as that run's final model.
In conclusion, these were the results for the full attention model, along with the sparse attention models that had the largest reduction in training time:
Full attention - test acc: 96%, total time: 284.28 min
Local (window: 8) - test acc: 94%, total time: 252.59 min
Strided (stride: 2) - test acc: 90%, total time: 259.61 min
For each of the strided models, the time reduction is minimal. We believe the sequence length of 256 that we are working with is too short
for the savings to outweigh the overhead of the sparse attention patterns. We believe that if the reviews were 10x longer, we would see a larger
decrease in training time from the sparse attention models. For the strided method especially, a large stride ended up requiring more time to
train than the full attention model, even though it theoretically does less work.

## Ethical Considerations:

Almost all ethical concerns of our model come from the chance that it misclassifies reviews. We believe our model might struggle with text
that includes ambiguous sentiment such as sarcasm. These misclassifications could raise serious ethical concerns in real-world use. For example,
suppose this model were used on Amazon’s shopping website to showcase positive reviews of a product. If an inappropriate comment were misclassified
as positive, the website would be endorsing it to millions of users, and depending on its content, it could cause harm or conflict. The training data
also has limits. It contains only English reviews and excludes three-star reviews, so the model may perform worse on mixed opinions and on writing
styles that are underrepresented in the data. To reduce these risks, low-confidence predictions would be sent to human review, and reviews would
pass a separate toxicity filter before being shown to users.

## General Limitations

The following are general limitations that apply to all three models:

1. Ambiguity: Any form of ambiguity can mislead our models. This includes cases such as sarcasm or mixed reviews. In such cases, the models
   would take the phrase literally or choose a sentiment without confidence. As this is a problem that humans also often struggle with, the solution
   would be to develop a much more complex model that can detect tone and understand external context. This could be achieved by adding more
   parameters/layers to the model, training the model on more data, or training additional models separately.
2. Truncation: Our models enforce a 256-token limit, and any tokens past this point are truncated. If the central part of a
   review comes after 256 tokens, the models would miss crucial information, resulting in an inaccurate predicted sentiment. The only way to avoid this
   would be to enforce a maximum word count for reviews.
   Sparse Attention Limitations:
   Depending on the sentence structure, local and strided sparse attention patterns are polar opposites:
3. Local attention: if the distance between the words that contribute most to the review's sentiment is greater than the local window radius,
   the local attention model would miss this relationship. The solution would be to increase the window radius.
4. Strided attention: if consecutive words of a phrase matter most together for the review's sentiment, a large enough stride can skip this entire
   phrase. The solution would be to decrease the stride.

## Authors:

Adrian Kmiec: implemented the preprocessing layer + implemented the AmazonSentimentClassifier architecture + implemented the training loop + implemented FlexAttention, block-mask logic, and strided attention + performed all training + wrote the results, discussion, and conclusion of the report.

Alex Kaminsky: assisted with planning + assisted with development, including the mask functions + assisted with architecting the model + edited and proofread the report + responsible for data exploration and modelling.
