import os

def load_newsgroups(data_path):
    documents = []
    labels = []

    for category in os.listdir(data_path):

        category_path = os.path.join(data_path, category)

        if not os.path.isdir(category_path):
            continue

        for file in os.listdir(category_path):

            file_path = os.path.join(category_path, file)

            try:
                with open(file_path, "r", encoding="latin1") as f:
                    text = f.read()

                    # remove headers roughly
                    if "\n\n" in text:
                        text = text.split("\n\n",1)[1]

                    documents.append(text)
                    labels.append(category)

            except:
                continue

    return documents, labels


if __name__ == "__main__":

    path = "data/20_newsgroups"

    docs, labels = load_newsgroups(path)

    print("Documents:", len(docs))