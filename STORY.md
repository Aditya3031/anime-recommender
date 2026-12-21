# The story behind this project

## Where the idea came from

I watch a lot of anime, and I've always been a little disappointed by the recommendations I get. They're
usually the same 50 popular shows for everyone. I wanted to understand how real recommendation systems work,
the kind Netflix, Amazon or YouTube run, and whether I could build something better than "most popular".

I also noticed that most recommender projects online stop at a single model (usually matrix factorisation)
on MovieLens. Real companies don't work that way. They use **two stages**: a fast model to find a few hundred
candidates, then a smarter model to rank them. I wanted to build that properly, on a big real dataset.

## What I planned to do

- Use a large public dataset of MyAnimeList ratings (148 million ratings) and sample it down to something my
  laptop can handle.
- Define success carefully. A hit is a held-out title the user rated **8 or higher**, meaning something
  they loved, not just something they watched.
- Build several retrieval models (popularity, Item-KNN, EASE and a content model based on genres and tags).
- Add a LightGBM ranking model on top that combines all their signals.
- Handle **cold start**: new titles that nobody has rated yet.
- Make a demo anyone can try without installing anything.

## The challenges

**The data was huge.** The ratings file is 1.8 GB. Loading it all crashed my machine, so I sampled users by
hashing their id and read the file through a memory map.

**Getting the evaluation right.** The data has no timestamps, so I couldn't do a "predict the future" split.
I split each user's ratings randomly and kept separate groups of users for tuning, for training the ranker and
for the final test. Otherwise the ranker would have been graded on users it had already learned from.

**EASE surprised me.** It's a simple linear model with a closed-form solution, just one matrix inverse with no
training loop. It beat Item-KNN by 40%. The fanciest approach is not always the best one.

**Making the ranker earn its place.** A ranker on top of a strong model like EASE only helps if it gets
signals EASE doesn't have. The most useful one turned out to be a second EASE model trained only on titles
people *loved*. "What will they watch" and "what will they love" are
different questions. In the end the two-stage system improved recall@20 by 6.7% and NDCG@20 by 9% over EASE
alone, and much more for heavy users.

**A demo with no server.** I didn't want to pay for hosting, so I exported the strongest neighbours of each
title to JSON, and the browser does the maths itself.

## What I learned

- How production recommenders are actually structured, and why.
- Evaluation design (what counts as a hit, how to split, which users to test on) shapes the results more than
  the model choice.
- Simple, well-understood models are great baselines, and sometimes hard to beat.
- Coverage matters too. A recommender that shows everyone the same hits is not doing its job.

## What still needs work

- **A time-based split.** Once I find data with timestamps, I want to test "predict the future from the
  past", which is more realistic and will probably give lower numbers.
- **The full model in the demo.** The demo only runs stage one (EASE). A small API would let it run the
  ranker too.
- **Better cold start.** Using synopsis text embeddings instead of only genres and tags.
- **A neural retriever** (two-tower model) for more diverse candidates.
- **Implicit signals** like watch time or clicks, which real services use but this dataset doesn't have.
