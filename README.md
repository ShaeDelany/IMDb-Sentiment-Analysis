# IMDb Sentiment Analysis
Shae Delany | MATH 166 | Claremont McKenna College

## Project Overview

The main goal of this project is to answer the question: Do More Complex Models Classify Sentiments Better? We compare a traditional *logistic regression model*, a *3-layer convolutional neural network*, and a *3-layer self-attention network* to see which predicts positive and negative reviews with the highest accuracy. 

All of the preprocessing, training, evaluation, and visualizations are found in a single [Google Colab notebook](IMDb_Sentiment_Analysis.ipynb).

## Dataset 

I used the [Stanford IMDb Large Movie Review Dataset](https://huggingface.co/datasets/stanfordnlp/imdb), which contains 50,000 movie reviews that has a binary label. The binary label (0) is a negative review, and the binary label (1) is a positive review. 

## Experiment Setup

I used a balanced subset of 10,000 reviews to have this project be more computationally manageable. I then split the data points into training, validation, and test sets. The table below show how this experiment is split up into these sets. 

| Dataset | Negative reviews | Positive reviews | Total |
| --- | ---: | ---: | ---: |
| Training | 3,500 | 3,500 | 7,000 |
| Validation | 500 | 500 | 1,000 |
| Testing | 1,000 | 1,000 | 2,000 |

The training set is used to learn the model parameters, the validation set is used to monitor the performance on unseen data during training, and the test set is used to evaluated the trained models on reviews that weren't used to fit these parameters. It is also important that both classes were equally represented, and that these splits are the exact same for all three models so the results were as controlled as possible. I then used a random seed of 42 to make the sampling and training process more reproducible. 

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

To explore the representation of the GloVe embeddings, I sampled 1,500 training reviews and averaged their available word embeddings. I then applied PCA to reduced these 50-dimensional vectors to two dimensions and plotted the reviews according to their positive or negative label. 

![PCA visualization of averaged GloVe review embeddings](figures/pca.png)

This visualization is a way to explore is the two classes form distinct groups in the embedding space. Averaging removes word order, and reducing the vectors to two dimensions discards information, so the overlap between the classes is not surprising. Also note that PCA is only for visualization purposed and it is not used as an input to any of our models. It just helps use understand the GloVe representations used by the numeral networks. 

## Model 2: Convolutional Neural Network 

This model is designed to identify local patterns in a sequence. For example, it finds short combinations of words that indicate positive or negative sentiment. For this project, we use three dimensional convolutional layers with a kernel size of 3. 

```
Word IDs → GloVe + Positional Embeddings → 3 Convolution layers → Global max pooling → Fully connected classification head → Positive/negative prediction
```

Each convolutional layer processes a word and its immediate neighbors. I originally ran this experiment with 1 layer, and it's accuracy was not great, so the deeper networks are  important for analyzing our results. These layers allow the convolutional neural network to learn local patterns instead of relying entirely on term frequency features. The one limitation of this model is that is can't communicate with distant positions, and that is what inspires our third model. 

## Model 3: Self-Attention Network 

This model allows each token to directly interact with other tokens in a sequence. This is the main difference from our convolutional neural networks where it can include those far away. This model is given an input matrix *X*, then learned linear maps create queries, heys, and value matrices. Then we find the scaled inner products to calculate the attention matrix. Softmax is applied and the we can get our attention output $Y=AV$. 

$$ 
Q = XW_Q, \qquad K=XW_K, \qquad V=XW_V
$$
$$
A=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{h}}\right)
$$
$$
Y=AV
$$

I use 3 stacked single-head self-attention blocks, then mean pooling to get the predicted probability. 

```
Word IDs → GloVe + Positional Embeddings → 3 Self-attention layers → Mean Pooling → Fully connected classification head → Positive/negative prediction
```

![Self-Attention Weight Heatmap](figures/attention_Heatmap.png)

This heatmap visualizes attention weights for an example review. Rows represent query words, and columns represent key words. Darker regions indicate larger attention weights. This gives us information on which positions interact with each other.  

## Shared Training and Evaluation

The convolutional neural networks and self-attention were trained using the same procedure: 256 tokens, 50 word embedding dimension, 3 layer depth, 64 batch size, 8 epochs, Adam optimizer, 0.001 learning rate, and both use binary cross entropy loss to determine how confident the models are at predicting a positive or negative review. The graph below compares the training and validation loss of our convolutional neural network and self-attention models. 

![CNN and Self-Attention Loss](figures/training_validation_loss.png)

Both show decreasing training loss which tells us that they learn from the training data. However, validation loss stops improving and begins to increase or fluctuate in later epochs. This is evidence of overfitting where the model may be getting better at predicting on our training data and not on unseen data. 

## Results

![Test Accuracy comparisons](figures/model_accuracy.png)

As we can see, the logistic regression has the highest test accuracy of 85.5% with the smallest loss. But our 3-layer convolutional neural network and self-attention models have an accuracy of 81.5% and 81.9% respectively. This means that all 3 layers performed way better than random guessing. This suggests that term frequency gives the strongest signals for IMDb movie review classification, and the complexity of convolution and self-attention don't necessarily translate into higher accuracy under our assumptions. 

In addition to prediction accuracy, I compare how much computation each architecture needs. 

![Model complexity](figures/model_complexity_comparison.png)

The more complex models have additional representational capabilities, but they also require more computation. In the IMDb classification experiment, logistic regression provides the best observed accuracy with a much simpler architecture.

But overall accuracy doesn't reveal what kinds of mistakes the models may make. To investigate, I calculated a confusion matrix for each model to see classification outcomes of true positives, true negatives, false positives, and false negatives. 

![Confusion matrices for the three models](figures/confusion_matrices.png)

Comparing these outcomes helps determine whether a model is more likely to misclassify positive and negative reviews. Below are a few interesting examples found from our models.

**Logistic Regression False Positive:** "I enjoyed the beautiful scenery in this movie the first time i saw it when i was dunderklumpen is kind of cute for kiddies in a corny way it reminded me of hrpuffinstuff on sat mornings its swedish backdrops make it easy on the eyes don't expect older kids to be interested as the live action animation is way behind the times and most older kids will get bored this is definitely an under age set movie and a nice bit of memories for those of us who were little kids in"

**Logistic Regression False Negative:** "okay i think we're all agreed that michael jackson was the low point and the special effects too but please keep in mind that this was not a big budget film okay not every film gets as much of a budget as harry potter or star wars however i thought it was pretty funny altogether b nothing that would in my opinion waste your time parodies are always fun to watch and just because it wasn't big budget doesn't mean it's bad i think this was a good movie if weak at some points hope this comment helps angela"

**CNN False Positive:** "i really liked this quirky movie the characters are not the bland beautiful people that show up in so many movies and on tv it has a realistic edge with a captivating story line the main title sequence alone makes this movie fun to watch"

**CNN False Negative:** "now this is classic a friend of mine told me about this flick saying that it's incredibly lame stupid retarded and moronic he also said that i'd love it to my surprise i found it available from netflix and rented it at once i'm just shocked that i had never heard of it before if i could give it an eleven i would"

**Self-Attention False Positive:** "i really liked this quirky movie the characters are not the bland beautiful people that show up in so many movies and on tv it has a realistic edge with a captivating story line the main title sequence alone makes this movie fun to watch"

**Self-Attention False Negative:** "okay i think we're all agreed that michael jackson was the low point and the special effects too but please keep in mind that this was not a big budget film okay not every film gets as much of a budget as harry potter or star wars however i thought it was pretty funny altogether b nothing that would in my opinion waste your time parodies are always fun to watch and just because it wasn't big budget doesn't mean it's bad i think this was a good movie if weak at some points hope this comment helps angela"


## Controlled Experiment: Long-Range Dependencies

for this experiment, I created a synthetic classification to isolate the distance between words from other factors. This could be vocabulary, writing style, or overall difficulty of each review. The IMDb dataset does not isolate long distances between words, so that sparked the idea to test this. 

For our experimental design, each synthetic sequence contains 32 tokens where a query token is at position 0, and a target token is places at position *d*. We test different values of *d* to see how well the CNN and self-attention perform. 

![Controlled Experiment](figures/experiment_distance_dependency.png)

As we can see, a 3-layer CNN with a kernel size of 3 can access information up to three positions away from the first token. But after, the receptive field can't contain the target when *d* is greater than 3 and it can't achieve better than 50% accuracy. Self-attention does not have the same local receptive-field restriction. A query token can directly attend to a target anywhere in the sequence. The distance-by-distance results in the notebook measure how well it actually learns and generalizes this.

## Conclusion

This project proves to us that increasing model complexity does not necessarily improve performance on a particular dataset. Logistic regression achieves the highest test accuracy and it is our simplest mode. Even though it is simple, it captures the most relevant information compared to the convolutional neural network and self-attention model. 

The other 2 models, however, still achieve strong results relative to random guessing. They can learn relationships between words in ways that logistic regression cannot model, so they are still extremely useful. The convolutional neural network is great as finding local patterns, and the controlled experiment especially highlights why self-attention is well suited for tasks requiring access to any long-range information. 

The primary takeaway is that selecting a model should depend on what you are asked to do, the way the data is represented, the amount of available training data, and many other things. A more complicated model is not automatically a better model. 

## Limitations and Future work

- The dataset size is smaller where it only analyzes 10,000 of the available 50,000 labeled reviews. Testing on the larger dataset could change the comparison.
- The reviews are truncated to the first 256 tokens, so there could be lost information that is important.
- Both neural networks train for eight epochs without stopping earlier. Selecting the model checkpoint with the lowest validation loss could improve generalizations.
- The results are based on one single dataset. Cross-examining with other data from different sites would be interesting to see.

# Reproducing the Project

The entire project can be reproduced in one Google Colab notebook. Download or open [IMDb_Sentiment_Analysis.ipynb](IMDb_Sentiment_Analysis.ipynb) in Google Colab, connect to the CPU/GPU, then select **Runtime → Run All**. The notebook loads the IMDb dataset, downloads the pre-trained GloVe embeddings, preprocesses the reviews, trains all 3 models, evaluates their predictions, produces visualizations, and run the synthetic experiment. 

The main software packages are Python, NumPy, pandas, Matplotlib, scikit-learn, and PyTorch. 

















