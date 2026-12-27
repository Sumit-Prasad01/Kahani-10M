# Evaluation Report — pretrain_bpe_200m (val)

## Metrics

| Metric | Value |
|---|---:|
| `loss` | 1.4307 |
| `perplexity` | 4.1817 |
| `bits_per_byte` | 0.5123 |
| `tokens_evaluated` | 409600.0000 |
| `tokens_per_sec` | 165653.7227 |
| `rep3_mean` | 0.0425 |
| `rep3_std` | 0.0225 |
| `distinct_mean` | 0.5847 |
| `distinct_std` | 0.0148 |
| `proper_ending_mean` | 0.6667 |
| `proper_ending_std` | 0.1667 |
| `copy_from_train_mean` | 0.8889 |
| `copy_from_train_std` | 0.0962 |

## Samples

### Sample 1 (seed=101, rep3=0.159, distinct=0.477, eos=False)
**Prompt:** `Once upon a time, there was a little`

> boy named Tim. Tim loved to play games with his friends. One day, they decided to play a game of hide and seek. Tim was very good at hiding. He could find the best hiding spot behind a big tree. Tim started to count, "One, two, three, four..................." Tim looked around and saw a big tree. He thought, "I can hide behind that tree." Tim put his foot under the tree. He looked for a good spot. He saw a big rock near the tree. Tim counted to ten

### Sample 2 (seed=101, rep3=0.056, distinct=0.508, eos=False)
**Prompt:** `One sunny morning, Lily and her dog`

> , Spot, went to the park. They saw a big hill. Lily said, "Let's go up the hill!" Spot barked, "Yes, let's go!" They walked up the hill, following the path. When they got to the top, they saw a big, scary monster. The monster was angry and hungry. Lily and Spot were scared. They did not know what to do. Then, they saw a man with a big bag. He opened the bag and ate some yummy food. Lily and Spot felt better. They were not scared anymore. The monster said, "Thank you for eating my food

### Sample 3 (seed=101, rep3=0.037, distinct=0.514, eos=True)
**Prompt:** `Tom found a shiny red ball in the`

> park. He was very happy. He played with the ball all day. The ball became very dirty. Tom didn't like the dirty ball and it made him very dirty. Tom took the ball home to wash it. He put a soft cloth on the dirty ball. He rubbed the ball with the cloth and it made it clean. Tom's mom saw the clean ball and smiled. She said, "Tom, you are a very good player. I love you." Tom smiled and said, "I love you too, Mom!"

### Sample 4 (seed=101, rep3=0.127, distinct=0.461, eos=False)
**Prompt:** `The tiny bird wanted to fly over the`

> lake. The bird flew up and up until it saw the lake. The bird thought, "I want to fly into the lake!" The bird flew down to the lake. The bird saw a big bear on the lake. The bear was sad. The bird asked the bear, "Why are you sad?" The bear said, "I am hungry. I want to be free and fly." The bird thought for a moment and said, "I will help you. Let's eat together." The bird and the bear ate some yummy carrots. They became good friends. The bird was happy and said, "Thank you, bear

### Sample 5 (seed=101, rep3=0.021, distinct=0.657, eos=True)
**Prompt:** `At bedtime, Mom told a quiet story about`

> a little girl who was sad. Mom said, "I think the sun is too hot, and I want to help the little girl." Mom smiled and said, "That's okay, but you have to be quiet. The sun is not hot anymore. It will come back when it rains." The little girl was still sad, but she listened to her mom. She went to bed with a big smile on her face, knowing she had done something nice for the little girl.

### Sample 6 (seed=101, rep3=0.000, distinct=0.938, eos=True)
**Prompt:** `Sam and Mia shared a big blue`

> ball. They played together all day, and they became the best of friends.

### Sample 7 (seed=202, rep3=0.040, distinct=0.492, eos=False)
**Prompt:** `Once upon a time, there was a little`

> girl named Lily. She had a big heart and loved to help her mom. One day, Lily's mom asked her to help. Lily was happy to help her mom. Lily saw a box in the kitchen. She thought, "I will put this pretty powder in the box." She asked her mom, "Can I help you with the powder?" Her mom said, "Yes, you can." Lily and her mom mixed the powder with the sweet powder. They put the powder on the cake. When the cake was done, they ate it together. It was a very yummy cake. Lily was happy she could help her

### Sample 8 (seed=202, rep3=0.019, distinct=0.569, eos=True)
**Prompt:** `One sunny morning, Lily and her dog`

> , Spot, went to the park. They played on the swings and the slide. They were having so much fun. But then, a big wind came and blew Lily's toy away. Spot ran to catch it, but he could not reach it. Lily was sad, but she knew she could ask her mom for help. They went to the park and found the toy. Lily was so happy to have her toy back. She thanked Spot and gave him a big hug. From that day on, Lily and Spot were best friends.

### Sample 9 (seed=202, rep3=0.020, distinct=0.559, eos=True)
**Prompt:** `Tom found a shiny red ball in the`

> park. He was very happy and played with the ball all day. But then, something unexpected happened. The ball started to roll very fast. It went faster and faster, until it went through the bushes. Tom was scared, but he kept playing with the ball. He kicked it again and again, and it went into the bushes. Then, the ball stopped rolling and went back to where it had been. Tom was happy to find the ball and went home with a big smile on his face.

### Sample 10 (seed=202, rep3=0.025, distinct=0.492, eos=True)
**Prompt:** `The tiny bird wanted to fly over the`

> river. The bird told the bird to stay on the ground. The bird did what the bird said. The bird flew up to the tree and found a big rock. The bird tried to fly, but the rock was too heavy. Then, something unexpected happened. The rock started to move! The rock was not a rock at all. It was a big turtle! The turtle said, "Hello, bird! I was hiding in the river. I can help you fly." The bird was very surprised. The turtle helped the bird get on the raft. They became good friends and flew together in the sky.

### Sample 11 (seed=202, rep3=0.029, distinct=0.676, eos=True)
**Prompt:** `At bedtime, Mom told a quiet story about`

> all the people in the classroom. The quiet room was now quiet and the quiet room was quiet. Sue felt happy and loved. She went to bed and dreamed of her friends.

### Sample 12 (seed=202, rep3=0.000, distinct=0.778, eos=True)
**Prompt:** `Sam and Mia shared a big blue`

> fruit with the bird. They all ate the fruit and were very happy. The moral of the story is that sharing makes everyone happy.

### Sample 13 (seed=303, rep3=0.087, distinct=0.484, eos=False)
**Prompt:** `Once upon a time, there was a little`

> girl named Lily. She loved to help her mom in the kitchen. One day, Lily's mom asked her to help her put on a big plate. Lily went to the kitchen and saw the big plate. She picked it up and put it on the table. But she was not careful. The plate broke and the big plate fell on the floor. Lily was sad because she loved her big plate. Her mom came into the kitchen and saw the broken plate. She said, "Don't worry, Lily. We can fix it together." They got a big, soft chair and put it back on the plate. Lily was

### Sample 14 (seed=303, rep3=0.057, distinct=0.491, eos=True)
**Prompt:** `One sunny morning, Lily and her dog`

> , Spot, went to the park. They saw a big slide and a swing. Lily said, "Wow, Max, look at the slide!" Spot barked and jumped off the swing. They went to the slide and had a great time. After playing at the park, Lily and Spot went home. They were tired but happy. They had a fun day at the park. Lily's mom made them yummy sandwiches. They ate the yummy sandwiches and said, "Thank you, Mom, for the delicious sandwich!"

### Sample 15 (seed=303, rep3=0.032, distinct=0.500, eos=False)
**Prompt:** `Tom found a shiny red ball in the`

> park. He loved to play with it. He would throw it, kick it, and even lie on it. Tom would always remember that he was honest and would always stay with his friends. One sunny day, Tom and his friends went to the park to play. They ran, jumped, and had so much fun. Tom felt happy and safe. He knew that being honest was the best way to have fun. After playing, Tom and his friends went home. They were tired but happy. They had a great day playing with the big red ball. Tom was always honest and said thank you when he was done.

### Sample 16 (seed=303, rep3=0.043, distinct=0.563, eos=True)
**Prompt:** `The tiny bird wanted to fly over the`

> river. The bird asked the other birds for help. The other birds came to help the small bird. They all worked together to move the big tree. The big tree moved slowly and carefully. The small bird was happy. The big tree and the small bird were successful in helping each other. They learned that working together can help solve problems.

### Sample 17 (seed=303, rep3=0.016, distinct=0.523, eos=False)
**Prompt:** `At bedtime, Mom told a quiet story about`

> a talking cat and a little dog who liked to talk. Mom read a story about a cat and a dog who also loved to play. They all lived in a small house, and the cat and dog became good friends. One day, they found a big, shiny coin on the table. The cat said, "I want to buy this coin, please." The dog looked at the coin and said, "Okay, but be careful." They gave the coin to the cat, and she was very happy. Later, the cat went to the kitchen to make a cake. But when she opened the cake, she found a

### Sample 18 (seed=303, rep3=0.000, distinct=0.844, eos=True)
**Prompt:** `Sam and Mia shared a big blue`

> apple. They both felt very happy and proud. From that day on, Tim and Mia played together with their green apples, and they had lots of fun.

