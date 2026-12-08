## Full vs Sparse Attention transformers For Amazon Review Sentiment Analysis

Refer to trainAmazonClassifier.py for implementation of this project.

This project fine-tunes a BERT encoder with a binary classification head on the amazon dataset to perform sentiment analysis.
This project also experiments with local and strided attention patterns. All 3 models are bench marked on test set accuracy
and the time took for training.

## Model Architecture

![Amazon sentiment classifier architecture](images/arc-diagram.png)

## Attention Variants

![Full, local, and strided attention patterns](images/attn-variations-diagram.png)

To Summarize, the forward pass of our architecture would generally include:
First the appropriate sparse pattern is applied on the attention mask on the tokenized input. (if one is used)

then its fed into the transformer encoder (BERT) as does the following:
First the bert encoder has an embedding block used to translate tokenid's from the input
then bert encoder consists of 12 'bert layers' that each consist of ((multi-headed attention -> add+norm) -> forward pass -> add+norm)
then finishes off with a pooling layer on the result of these 12 layers.

Then we feed this into our binary classifier head to return positive or negative.

Below is a more technical in-depth tree representation of our model which describes each layer and its parameters:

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

Parameter count referring to the in_features and out_Features from above:

for BertSelfAttention
(query): Linear(in_features=768, out_features=768, bias=True) = 768*768 + 768 = 590592
(key): Linear(in_features=768, out_features=768, bias=True) = 768*768 + 768 = 590592
(value): Linear(in_features=768, out_features=768, bias=True) = 768\*768 + 768 = 590592
= 590592 + 590592 + 590592 = 1771776

for bert output1:
Linear(in_features=768, out_features=768, bias=True) = 768 \* 768 + 768 = 590592
LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True) = 768 + 768 = 1536 (add twice for add + norm)

for BertIntermediate:
(dense): Linear(in_features=768, out_features=3072, bias=True) = (768 \* 3072) + 3072 = 2362368

for BertOutput2:
(dense): Linear(in_features=3072, out_features=768, bias=True) = (3072\*768) + 768 = 2360064
(LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True) = 768 + 768 = 1536

this was for 1 bert layer, when summing on these values = 1771776 + 590592 + 1536 + 2362368 + 2360064 + 1536 = 7087872
the bert encoder has 12 bert layers = 12 \* 7087872 = 85054464

then it also applies a pooling layer:
for BertPooler
Linear(in_features=768, out_features=768, bias=True) = 768 \* 768 + 768 = 590592

and for our binary classifier:
for binary classifier = (768 \* 2) + 2 = 1538

together this summs to = 85054464 + 590592 + 1538 = 85646594

additionally for the tokenizer the bert encoder trains:
(word*embeddings): Embedding(30522, 768, padding_idx=0) = 30522 * 768 = 23440896
(position*embeddings): Embedding(512, 768) = 512 * 768 = 393216
(token_type_embeddings): Embedding(2, 768) = 2 \* 768 = 1536
(LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True) = 768 + 768 = 1536 (twice for add + norm)

alltogether this sums to = 85646594 + 23440896 + 393216 + 1536 + 1536 = 109483778 parameters for the whole architecture

Examples of how the model performs on two actual examples from the test set: one successful and one unsuccessful:
all 3 models seemed to output the same results for the following reviews:
successful:
review: 'Great CD: My lovely Pat has one of the GREAT voices of her generation. I have listened to this CD for YEARS and I still LOVE IT.
When I'm in a good mood it makes me feel better. A bad mood just evaporates like sugar in the rain. This CD just oozes LIFE.
Vocals are jusat STUUNNING and lyrics just kill. One of life's hidden gems. This is a desert isle CD in my book. Why she never
made it big is just beyond me. Everytime I play this, no matter black, white, young, old, male, female EVERYBODY says one thing
"Who was that singing ?"'
expected = "positive", outputs "positive"
unsuccessful:
review: 'Great Beginning...poor ending: Parricia Corwell, Cruel & Unusual was breathtaking in the beginning! Her relation to her
family, her dedication to her work exeptional. However, this story began to get boring towards the end...the ending, not too great.
expected = "positive", outputs "negative"

## Data:

For this study, we used the Amazon Review Polarity dataset constructed by Zhang et al. [2015] found from Kaggle.
The Amazon review polarity dataset provides millions of real reviews scraped from Amazon structured into the columns title,
text, and polarity regarding the Amazon review. Given the five star structure of Amazon reviews, this dataset maps the star
ratings to binary sentiment labels. Reviews below three stars are labeled as negative, reviews above three stars are labeled as positive,
and reviews that are three stars are discarded. The data, as stands, has even representation between classes (50/50 split), as well as nearly
identical average review lengths for both classes.
For the preprocessing layer, only basic data organization was applied to our dataset, such as removing null values, chaning polarity from (1,2) to (0,1) concatenating title with review, etc. After observing samples of our data, we agreed that it would not require any complex alogrithms to either clean the data, and as well given the size of this dataset, we believed synthetic data using data augmentation wouldnt be necessary. The preprocessing finishes off by applying the tokenizer provided by BERT to tokenize the dataset so its ready to be fed into the bert encoder.
The data set comes with a train set (3.6 million rows) and a test set (400,000 rows). we tested with various amounts of data for training and we noticed
that after about 300,000 training points, the accuracy gain was very minimal. Thus, for the sake of time, we only used 300,000 data points for training
in total. We used train_test_split from sklearn.model_selection to perform a stratified random sample splitting the data 85%/15% of the 300,000 training
points into the training and validation set respectfully, which also maintains the ratio between positive and negative reviews between the two sets

## Training:

![Amazon sentiment classifier architecture](images/best_training_curves.png)
The graphs above portray the training curve of the validation set accuracies using the hyperparameters that outputted the best results.
more specifically:

1. The full attention transformer with the best accuracy
2. The local attention transformer with the biggest decrease in training time with decent accuracy
3. The strided attention transformer with the biggest decrease in training time with decent accuracy

The logs for all training performed that was menitoned in our final report with the exported weights for each model can be found in /training-results.

Tuning hyperparameters:

General Hyperparameters:
number of epochs: starting with the full attention model, we retrained on multiple samples of data and we noticed that the accuracy typically converged
after 3 epochs epochs, thus for any unexpected gains, we trained the rest of the models for 7 epochs.
Learning rate: we tested with the recommended optimizer (adamW) and lr (2e-5) mentioned in the documentation of BERT.
Batchsize: for the limited resources that we had we tried to keep it low, we tested a few and found that 8 was one that work well for us.
Sequence-length: given our data, we found that majority of the review lengths were less than 256 tokens. Thus we chose 256 as our sequence length
as we tried to keep this parameter low given the limited resources we had.

Sparse Attnetion Hyperparameters:
local window radius: we started off with a reasonable small window radius of 3 and retrained with larger windows incrementing the window radius in jumps
until we could confirm a pattern.
strided legnth: similarly, we started off with the smallest stride of 1 and retrained while incrementing, until the accuracy diverged pretty quick.

## Results:

we tested each model on test set accuracy and total time required for training.
Note that we used the best checkpoint for each training loop as that training's final best validation accuracy.
In conclusion, these were the results for the full attention model along with the sparse attention models that had the largest dip in training time:
full attention - Testacc - 96% total time - 284.28 min
local (window:8) - Testacc 94% total time - 252.59 min
strided (stride:2) - Test acc- 90% total time - 259.61
for each of the strided models the time reduction is minimal. We believe due to the sequence length of 256 that we are working with, the sequence
length is too small to outweigh the overhead of the sparse attention patterns. We believe that if the reviews were 10x longer, we would see more
of a training time decrease from the sparse attention models. especially for the strided method, a large stride ended up requiring more time to
train than the full attention model, even though theoretically it was supposed to be doing less work.

## Ethical Consideration:

Description of a use of the system that could give rise to ethical issues. Are there limitations of your model? Your training data?
Almost all ethical concerns of our model come from the chance that it misclassifies reviews. We believe our model might struggle with text
that includes ambiguous sentiment such as sarcasm. These misclassifications could raise serious ethical concerns in real-world use. For example,
suppose this model were used on Amazon’s shopping website to showcase positive reviews of a product. If an inappropriate comment were misclassified
as positive, the website would be endorsing it to millions of users, and depending on its content, it could cause harm or conflict. The training data
also has limits. It contains only English reviews and excludes three-star reviews, so the model may perform worse on mixed opinions and on writing
styles that are underrepresented in the data. To reduce these risks, low-confidence predictions would be sent to human review, and reviews would
pass a separate toxicity filter before being shown to users.

## General Limitations

The following are general limitations that apply to all 3 models:

1. Ambiguity: Any form of ambiguity can mislead our models. This can include cases such as sarcasm, or a mixed review. In such an event, the models
   would take the phrase literally or choose a sentiment without confidence. As this is a problem that humans also often struggle with, the solution
   would be to develop a much more complex model that can detect tone and understand further external contexts. This could be achieved through adding more
   parameters/layers to the model, training the model with more data, or training additional models separately.
2. Truncation: Our Models enforce a 256 sequence limit, where any additional words past this point will get truncated. If the central part of the
   review is after 256 tokens, the models would miss crucial information, resulting in an inaccurate predicted sentiment. The only way to avoid this
   would be to enforce a maximum word count for reviews.
   Sparse Attention Limitations:
   Depending on the sentence structure, we can see that local and strided sparse attention patterns are polar opposites:
3. Local attention: if the distance between words that correlate the most towards the review sentiment is greater than the local window width,
   the local attention model would miss this relation. The solution would be to increase the width of the window.
4. Strided attention: if consecutive words of a phrase matter most together towards the review sentiment, a stride large enough can skip this entire
   phrase. The solution would be to decrease the stride.

## Authors:

Adrian Kmiec: implemented preprocessing layer + implemented AmazonSentimentClassifier architecture + implemented training loop + flex-attention & blockmask logic & strided attention + performed all training + wrote results/discussion/conclusion on report.
Alex Kaminsky:
