# Fluffy AI Studio 🧶

**Make it. Style it. Share it.**

Fluffy AI Studio is an AI-powered workspace designed for crochet creators and small businesses. It combines machine learning, generative AI and interactive 3D visualization to support product design, content creation and social media decision-making.

Developed as my General Assembly Data Science capstone, the project was inspired by my experience co-founding [Fluffy BH](https://www.instagram.com/fluffy.bh/), a crochet business in Bahrain.

## Project Overview

Small handmade businesses often have limited time and resources to design products, create engaging content and understand how their social media posts might perform. Fluffy AI Studio brings these tasks together in a single Streamlit application.

## Features

| Feature | Description |
| --- | --- |
| Engagement Predictor | Estimates Instagram likes and comments using post images, captions and metadata such as follower count, post type and posting time. |
| AI Caption Generator | Generates caption ideas tailored to crochet products in English or Arabic. |
| AI Photo Advisor | Analyzes product photographs and provides suggestions on lighting, background, composition and presentation. |
| 3D Crochet Designer | Provides an interactive crochet design and visualization workspace powered by CrochetPARADE. |

## Machine Learning Approach

The engagement prediction component uses a multimodal approach, combining visual information from post images, textual information from captions and structured post metadata.

The workflow includes:

1. Collecting and preparing Instagram post data.
2. Cleaning records and matching posts with their corresponding images.
3. Extracting image features and caption embeddings.
4. Preprocessing numerical and categorical metadata.
5. Training separate regression models to estimate likes and comments.
6. Evaluating predictions on held-out data and integrating the models into Streamlit.

## Technology Stack

- **Python** — data processing and machine learning
- **Pandas and NumPy** — data preparation
- **Scikit-learn and TensorFlow** — preprocessing and predictive modeling
- **Streamlit** — interactive web application
- **OpenRouter API** — AI caption generation and photo analysis
- **CrochetPARADE** — interactive 3D crochet visualization

## Getting Started

Clone the repository and navigate to the application directory:

```bash
git clone https://github.com/saradhaif/Capstone.git
cd Capstone/Fluffy_AI_Studio
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

### API Configuration

Obtain an API key from [OpenRouter](https://openrouter.ai/keys) and create a local file named `capstonekey.env` in the application directory:

```env
OPENROUTER_API_KEY=your_api_key_here
```

Keep this file private and exclude it from version control. The AI-powered features require a valid API key and internet access.

Ensure the trained models, preprocessing artifacts and crochet engine files required by the application are available before launching it.

### Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the studio.

## Business Value

Fluffy AI Studio demonstrates how data science can support creative entrepreneurship by helping small businesses:

- Reduce the time spent creating social media content.
- Explore potential engagement before publishing posts.
- Improve product photography and presentation.
- Experiment with crochet designs digitally.
- Make more informed content decisions using predictive analytics.

## Limitations and Future Improvements

Engagement predictions are estimates, not guarantees of actual performance. Instagram engagement can also be influenced by audience behavior, platform algorithms and external trends. AI-generated suggestions should be reviewed before use.

Future improvements include expanding the training dataset, improving model generalization, incorporating additional engagement metrics and further developing the design experience.

## Acknowledgments

- General Assembly — Data Science Immersive
- Fluffy BH — inspiration and business context
- CrochetPARADE — crochet visualization engine
- OpenRouter — generative AI integration

## Author

**Sara Dhaif** — Data Science and Business Analytics graduate

[GitHub](https://github.com/saradhaif) · [Portfolio](https://saradhaif.github.io/)
