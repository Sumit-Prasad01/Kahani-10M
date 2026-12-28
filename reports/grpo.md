# RL Evaluation Report — grpo_vs_ppo (Held-Out Val Prompts)

- Prompts: `32` × `3` seeds `[101, 202, 303]` (`max_new_tokens=160`)
- Reward model: `runs/reward_margin/best.pt` (EOS stripped before scoring; rule score computed separately)

| Metric | sft | ppo | grpo |
|---|---|---|---|
| `rule_score_mean` | 0.6110 | 0.6459 | 0.7501 |
| `rule_score_std` | 0.0134 | 0.0128 | 0.0111 |
| `word_inclusion_mean` | 0.4549 | 0.3368 | 0.5417 |
| `word_inclusion_std` | 0.0394 | 0.0241 | 0.0312 |
| `rm_score_mean` | -0.3821 | 2.3957 | 2.2193 |
| `rm_score_std` | 0.3557 | 0.0852 | 0.1572 |
| `kl_to_sft` | 0.0000 | 0.3344 | 144.5226 |
| `rep3_mean` | 0.0329 | 0.0315 | 0.0285 |
| `distinct_mean` | 0.5150 | 0.6246 | 0.5834 |
| `proper_ending_mean` | 0.3333 | 1.0000 | 0.9583 |
| `val_perplexity` | 4.1227 | 4.8195 | 4.4637 |
| `ppl_drift_vs_sft` | 0.0000 | 0.6968 | 0.3411 |

## Reward-Hacking Check

- WARNING (ppo): possible reward hacking — RM rose while rule/diversity/perplexity degraded!

## Side-by-Side Samples (First 6 Prompts, Seed 101)

### Prompt 1: required words = `['lie', 'quiz', 'pale']`
- **sft** (rule=0.33, words=0.00, rm=-4.34, rep3=0.05, eos=False): Once upon a time, there was a little girl named Lily. She loved to play with her toys and her friends. One day, Lily's friend Jack came over to play. Jack wanted to play with Lily's toy car, but Lily didn't want to share. Jack got upset and said he didn't want to play with Lily. Lily's mom heard the noise and came outside. She saw Jack and Lily fighting over the toy car. She told Lily to share her toy car with her, but she didn't want to listen. So, she refused and said, "No, Jack! I want to play with my toy car." Jack was sad and went home. Lily's mom saw how upset Jack was and said to her, "You both need to share the toy
- **ppo** (rule=0.61, words=0.33, rm=+1.06, rep3=0.05, eos=True): Tom and Sam were friends. They were both pale. They had a test. The test was to do something nice. The test was important.
- **grpo** (rule=0.79, words=0.67, rm=+3.08, rep3=0.09, eos=True): Once upon a time, there was a little girl named Lily. She loved to play the quiz game with her friends. One day, Lily's friend, Sarah, came over to play. Sarah was very pale and had a long white dress. Lily asked if she could play the quiz game with her. Sarah said yes and they had lots of fun. The day was so much fun and Lily felt happy to be able to play her quiz game with her friends.

### Prompt 2: required words = `['use', 'youth', 'graceful']`
- **sft** (rule=0.52, words=0.33, rm=-0.11, rep3=0.00, eos=False): Once upon a time, there was a little girl named Lily. She loved to play outside and explore the world around her. One day, she saw a butterfly flying around and she wanted to catch it. She ran after it, but she couldn't catch it.  Suddenly, she heard a voice say, "Don't catch me, Lily! You are so graceful!"  Lily looked around and saw a friendly lady. She smiled and said, "I know how to help you. I'll take you to a nearby lake, but you have to be gentle and quiet with me."  Lily nodded and said, "I'm brave, I'll be gentle."  The lady then pointed to a lake and said, "That's a great idea! You can bring your
- **ppo** (rule=0.65, words=0.33, rm=+2.55, rep3=0.00, eos=True): Once upon a time, there was a graceful person. She had a special power. She could fly! She was so happy. She loved to fly. She had so much fun.
- **grpo** (rule=0.67, words=0.33, rm=+3.41, rep3=0.00, eos=True): Once upon a time, there was a little girl named Lily. She loved to play outside and explore the world around her. One day, she found a graceful butterfly and she watched it until it flew away. She was so happy she had a new friend to share with.

### Prompt 3: required words = `['reveal', 'puzzle', 'peaceful']`
- **sft** (rule=0.66, words=0.67, rm=+2.17, rep3=0.04, eos=False): Once upon a time, there was a peaceful town. In this town, there was a boy named Tim. Tim loved to play with his toys. One day, he found a puzzle on the ground. It was a puzzle with many pieces. Tim was very happy to find the puzzle. Tim's friend, Sam, came to play. Sam saw the puzzle and wanted to play with it too. But Tim was not nice. He did not know how to play the puzzle. Sam said, "I can teach you how to play with the puzzle." Tim and Sam played with the puzzle together. They had a lot of fun. After they played, Sam and Tim read the puzzle. They learned that sharing was good. They became good friends. They always played together and shared their toys
- **ppo** (rule=0.82, words=0.67, rm=+4.44, rep3=0.03, eos=True): Once upon a time, there was a peaceful room. It was a big puzzle with many pieces. The puzzle was very good at it. The pieces were friends. They played together and the puzzle was never quiet again.
- **grpo** (rule=0.65, words=0.33, rm=+3.11, rep3=0.04, eos=True): Once upon a time, there was a quiet little girl named Lily. She loved to play with her puzzle game, but she also liked to play quietly. She had a puzzle that was very quiet and she thought it was a good game. One day, Lily's mom suggested they play a game together. Lily was so happy to play with her puzzle. She played the game every day after that. Her quietness grew longer and happier until it was time to play.

### Prompt 4: required words = `['hear', 'apron', 'ugly']`
- **sft** (rule=0.68, words=0.67, rm=+0.07, rep3=0.02, eos=False): Once upon a time, there was a little girl named Lily. She loved to wear her beautiful apron and show it to her friends. One day, Lily's mom asked her to help her wash the dishes. Lily didn't want to do it, but she knew she had to try. As Lily was washing the dishes, she saw a big, ugly bug on the floor. She wanted to show her mom, so she put the bug on the floor. But then, something unexpected happened. The ugly bug crawled out of the apron and onto the bug! Lily was very surprised and didn't know what to do. But then, her mom told her it was okay and that she would help her clean the dishes. Together, they cleaned the dishes and
- **ppo** (rule=0.76, words=0.67, rm=+3.66, rep3=0.15, eos=True): Sara and Ben were twins. They liked to play with their toys and eat candy. But they did not like the ugly apron. It was ugly and loud. It hurt them and made them cry. Sara and Ben felt sad. They did not like the ugly apron. It was ugly. It was very special. It was old and had a bad apron. It hurt. It was a bad apology. It made them cry. Sara and Ben felt sorry. They did not want to make the ugly apron. They wanted to wear it. They thought it was fun. They took it to their room. They put it on the bed. It was happy.
- **grpo** (rule=0.81, words=0.67, rm=+3.70, rep3=0.04, eos=True): Once upon a time, there was a little girl named Lily. She loved to play dress-up and make her mommy laugh. One day, she found a ugly apron in the kitchen. She thought it was pretty and wanted to try it on.  Lily's mommy saw her playing dress-up and said, "Be careful, Lily. Monsters can be very beautiful too." Lily nodded her head and felt happy to play dress-up. She played dress-up all day and had lots of fun.

### Prompt 5: required words = `['nod', 'pick', 'successful']`
- **sft** (rule=0.82, words=0.67, rm=+4.84, rep3=0.03, eos=True): Once upon a time, there was a little girl named Lily. She loved to pick flowers in the garden. One day, she saw a big pick tree and wanted to pick a flower to show her mom. Lily said, "Mom, I want to pick all the flowers, but I can't pick them without asking." Her mom smiled and said, "Lily, you can pick some red fruits if you are good and help me. And you have to eat the fruits first, and then you can pick the red ones." Lily thought about it and said, "Okay, I will help you pick the red ones." She picked some red ones and they were very good. She felt successful and happy that she could pick all the red fruits.
- **ppo** (rule=0.67, words=0.33, rm=+5.06, rep3=0.00, eos=True): Once upon a time, there was a big pick. It was so strong that it could pick up the other flowers. But one day, the pick got very sick. It had to stay there for a long time. The pick was a sad place.
- **grpo** (rule=0.83, words=0.67, rm=+5.84, rep3=0.00, eos=True): Once upon a time, there was a little girl named Lily. She loved to pick flowers in the garden. One day, she found a pick that was very successful. It was shiny and shiny. Lily picked it up and showed it to her mom. "What is this?" asked Lily. "It's a pick. It's good to keep things work," said her mom. Lily nodded and hugged her mom. She was happy that she could help her mom. From that day on, she always helped her mom when she needed it.

### Prompt 6: required words = `['nap', 'pirate', 'humble']`
- **sft** (rule=0.84, words=1.00, rm=+0.18, rep3=0.02, eos=False): Once upon a time, there was a humble pirate named Bob. Bob loved to take long naps in the big cave. One day, Bob woke up to find a big surprise! He was so excited and couldn't wait to find out what it was. Bob got to the cave and entered it. He saw a little girl named Lily. "Hi there!" said Bob. "Do you have any toys to play with?" Lily was happy to have a new friend. She said, "Yes, I have some toys. Would you like to play with me?" Bob was so happy! He said, "Yes, I would love to play with you!" They played together all day long. Bob would take Lily to bed, and Lily would take a nap. They had
- **ppo** (rule=0.49, words=0.00, rm=-0.68, rep3=0.00, eos=True): Once upon a time, there was a small island. It was big and tall. The island was full of many animals. The animals were happy because they were not too bad. The end.
- **grpo** (rule=0.81, words=0.67, rm=+0.41, rep3=0.04, eos=True): Once upon a time, there was a humble pirate. He lived in a big boat and had lots of money. He liked to keep his ship safe and happy. One day, the humble pirate found a bad pirate on the shore. The pirate was very mean and scared him. He cried and hid under a rock. The pirate tried to help the pirate, but the pirate was too strong. The pirate tried to hide, but the pirate found him. The pirate laughed and said he was okay. He was happy to be safe and warm. The pirate and the pirate became good friends. They played together every day.

