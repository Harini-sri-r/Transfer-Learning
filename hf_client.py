from transformers import pipeline

MODEL = 'distilbert-base-uncased-finetuned-sst-2-english'

classifier = None

def classify_text(text, model=MODEL):
    global classifier
    if classifier is None or classifier.model.name_or_path != model:
        classifier = pipeline('text-classification', model=model)

    return classifier(text, truncation=True)

if __name__ == '__main__':
    sample = 'I loved this movie!'
    print('Model:', MODEL)
    print('Input:', sample)

    try:
        prediction = classify_text(sample)
        print('Raw output:', prediction)
        if isinstance(prediction, list):
            print('\nFormatted:')
            for i, item in enumerate(prediction, 1):
                label = item.get('label')
                score = float(item.get('score', 0)) * 100
                print(f'{i}. {label} ({score:.1f}%)')
        else:
            print(prediction)
    except Exception as e:
        print('Error:', str(e))

