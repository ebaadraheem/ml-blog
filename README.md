# ml-blog

Code, data and results behind my machine learning blog posts.

I'm Ebaad Raheem. I'm learning how language models are post-trained (supervised fine-tuning, preference tuning and reinforcement learning) by doing it myself on small models, and I write up what I find.

Each post has its own folder here, with the exact code I ran and the results I reported, so anyone can check or rerun them.

- **Blog:** [ebaadraheem.online/blog](https://ebaadraheem.online/blog)
- **Models and datasets:** [Hugging Face](https://huggingface.co/ebaad19)
- **Updates:** [X](https://x.com/ebaadraheem19)

## Posts

| Date | Post | Folder | Models / data |
|---|---|---|---|
| Dec 2026 | [My model learned to copy its name, not remember it](https://www.ebaadraheem.online/blog/my-model-learned-to-copy-its-name-not-remember-it) | [`/2026-12-identity-sft`](/2026-12-identity-sft) | [HF collection](https://huggingface.co/collections/YOUR-HF-USERNAME/identity-sft) |


## Repository layout

```
ml-blog/
├── README.md
├── LICENSE
└── posts/
    └── <yyyy-mm>-<topic>/
        ├── README.md          # summary, results, how to rerun, link to the post
        ├── requirements.txt   # pinned versions for this post only
        ├── scripts/           # the exact code used
        └── results/           # tables and logs reported in the post
```

## How this repo works

- **Each folder stands alone.** A post's folder has everything it needs. Shared code is copied into each folder rather than imported, so later changes never break an older post.
- **Versions are pinned.** Every folder has its own `requirements.txt` with the library versions I used.
- **Published posts are frozen.** Each post is tagged when it goes live (for example `identity-sft-v1`), and the blog links to that tag. If I fix something later, the fix is noted in that folder's README.
- **No large files in git.** Model checkpoints and large datasets are on Hugging Face and linked from each folder's README.

## Running a post

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/ml-blog.git
cd ml-blog/posts/2026-12-identity-sft
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then follow that folder's README. Most experiments here run on a single consumer GPU; each README says what hardware and time it needs.

## Notes

These are learning projects and small-scale experiments: usually one model size, few runs and small test sets. Each post states its limits. If you spot a mistake or rerun something and get different results, please open an issue.

## License

Code is released under the [MIT License](LICENSE). Datasets and models on Hugging Face carry their own licenses, listed on their pages, and third-party datasets keep their original licenses.
