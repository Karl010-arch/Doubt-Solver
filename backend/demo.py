"""Example content for an explicitly requested demo database."""
from uuid import uuid4

def seed(store):
    if store.questions():
        return
    rows=[
        ("What is AI?","Artificial Intelligence","",["ai","beginner"],None),
        ("What is machine learning?","Artificial Intelligence","I'm new to AI. How is machine learning different from traditional programming?",["machine-learning","beginner"],"Traditional software follows rules written by a developer. Machine learning estimates patterns from examples, then applies them to new inputs. For instance, a spam filter learns which messages resemble spam."),
        ("Why does binary search take O(log n) time?","Programming","I understand the code but not how the time complexity is calculated.",["algorithms","dsa"],"Each iteration halves the number of possible elements. After k iterations, n/2^k elements remain. Setting this to 1 gives k = log2(n), so the running time is logarithmic."),
        ("How do SQL joins work with null values?","Databases","What happens when a key is missing on one side of a LEFT JOIN?",["sql","joins"],None),
        ("What is a derivative?","Mathematics","Could someone explain the intuition behind the slope of a tangent line?",["calculus","derivatives"],"A derivative measures instantaneous change. For f(x)=x², the derivative is 2x: at x=3 the slope is 6. You can obtain it by shrinking the interval used to estimate the average slope."),
        ("When should I use TCP instead of UDP?","Computer Science","I'm revising networks and struggling to compare real use cases.",["networking","tcp"],None),
        ("What is the difference between supervised and unsupervised learning?","Artificial Intelligence","Can you give a real-world example of each?",["ml","classification"],"Supervised learning uses labeled examples, such as pictures labeled cat or dog. Unsupervised learning identifies structure without labels, such as clustering customers by behavior."),
    ]
    for question,subject,details,tags,answer in reversed(rows):
        owner=str(uuid4())
        q=store.post({"question":question,"subject":subject,"details":details,"tags":tags,"force":True},owner)
        if answer:
            a=store.reply({"doubt_id":q["id"],"content":answer},str(uuid4()))
            if subject=="Mathematics": store.accept(q["id"],a["id"],owner)
