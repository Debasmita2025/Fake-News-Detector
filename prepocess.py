import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

def load_and_clean_data(path):
    data = pd.read_csv(path)
    data = data[['title', 'text', 'label']]
    data.dropna(inplace=True)
    data['text'] = data['title'] + " " + data['text']

    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r'[^a-z\s]', '', text)
        text = ' '.join([word for word in text.split() if word not in stopwords.words('english')])
        return text

    data['text'] = data['text'].apply(clean_text)
    return data
