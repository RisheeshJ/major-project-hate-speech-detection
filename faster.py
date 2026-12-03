import deep_translator
def preprocess(sample_text):
    sample_text = deep_translator.GoogleTranslator(source='auto', target='en').translate(sample_text)    
    return sample_text