# IMDb Sentiment Analysis
**Shae Delany | MATH 166 | Claremont McKenna College**

## Project Overview

The main goal of this project is to answer the question: Do More Complex Models Classify Sentiments Better? We compare a traditional *logistic regression model*, a *3-layer convolutional neural network*, and a *3-layer self-attention network* to see which predicts positive and negative reviews with the highest accuracy. 

All of the preprocessing, training, evaluation, and visualizations are found in a single [Google Colab notebook](IMDb_Sentiment_Analysis.ipynb).

## Dataset 

I used the [Stanford IMDb Large Movie Review Dataset(https://huggingface.co/datasets/stanfordnlp/imdb), which contains 50,000 movie reviews that has a binary label. The binary label (0) is a negative review, and the binary label (1) is a positive review. 

## Experiment Setup

I used a balanced subset of 10,000 reviews to have this project be more computationally manageable. I then split the data points into training, validation, and test sets. The table below show how this experiment is split up into these sets. 

| Dataset | Negative reviews | Positive reviews | Total |
| --- | ---: | ---: | ---: |
| Training | 3,500 | 3,500 | 7,000 |
| Validation | 500 | 500 | 1,000 |
| Testing | 1,000 | 1,000 | 2,000 |

The training set is used to learn the model parameters, the validation set is used to monitor the performance on unseen data during training, and the test set is used to evaluated the trained models on reviews that weren't used to fit these parameters. It is also important that both classes were equally represented, and that these splits are the exact same for all three models so the results were as controlled as possible. 

I then used a random seed of 42 to make the sampling and training process more reproducible. 

Before training, the reviews were converted into a consistent format. All text is lowercase, HTML tags were removed, and reviews are tokenized into words. The first 256 tokens for each review were saved. 

All three of our models use the same cleaned and truncated reviews, but depending on which model we are using, they have to be displayed in a different way. Logistic regression converts them into TF-IDF feature vectors, but the convolutional neural network and the self-attention model converts them into a sequence of word IDs. This step is important because models operate on numerical values and not just raw test. 

## Model 1: Logistic Regression

This is the baseline model for this project. It's a relatively simple model compared to our other two that learns how individual words and short phrases contribute to the probability of a positive review. 

Like I said before, the reviews are represented using Term Frequency-Inverse Document Frequency. This gives weights to words and phrases based on their frequency in a review and how common they are across the entire dataset. The vectorizer used individual words and two-word phrases to distinguish between text like "good" and "not good". This helps not sway our results bases on one individual word in a review. The model takes this vector x and learns a weight vector *w* and bias *b*. It produces a probability

$$
P(y=1\mid x)=\sigma(w^Tx+b)
$$

The sigmoid function then coverts the output into a value between 0 and 1. A probability of at least 0.5 will classify the review as positive since this is a positive feature weight. Phrases like "highly recommend" and "waste of time" are examples that may provide useful classification signals. 

## GloVe Word Embeddings

Unlike the logistic regression model, the neural networks use pre-trained GloVe embeddings to represent the text differently. These embeddings are important because they give the neural networks a richer representation of words than just individual IDs. 
Each word is represented by a 50-dimensional vector that encodes information that is learned, and then a $\mathbb{R}^{256x50}$ matrix is constructed using the training vocabulary. Any words that don't have an available embedding have a shared unknown-word token and shorter reviews are also passed to the maximum sequence length. They also learn positional embeddings to provide information about the order of the words. 










