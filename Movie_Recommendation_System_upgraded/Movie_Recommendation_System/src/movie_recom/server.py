from __future__ import annotations

from flask import Flask, jsonify, request

from .hybrid_recommender import HybridRecommender

app = Flask(__name__)

rec = HybridRecommender()


@app.route("/recommend", methods=["POST"])
def recommend_post():
    """Personalized recommendations.

    Body: {"user_id": <id>, "topk": 10, "genres": ["Comedy"]}
    For unknown/new users, falls back to trending (optionally genre-filtered).
    """
    data = request.json or {}
    user = data.get("user_id")
    topk = int(data.get("topk", 10))
    genres = data.get("genres")

    if user is None:
        return jsonify({"error": "send { 'user_id': <id> }"}), 400

    recs = rec.recommend(user, N=topk, genres=genres)
    return jsonify(recs)


@app.route("/recommend/<int:user_id>", methods=["GET"])
def recommend_get(user_id: int):
    recs = rec.recommend(user_id, N=10)
    return jsonify(recs)


@app.route("/similar/<int:movie_id>", methods=["GET"])
def similar_movies(movie_id: int):
    """Movies similar to the given movie (content-based)."""
    topk = int(request.args.get("topk", 10))
    return jsonify(rec.similar_movies(movie_id, N=topk))


@app.route("/trending", methods=["GET"])
def trending():
    """Trending / popular movies. Optional ?genre=Comedy and ?topk=10."""
    topk = int(request.args.get("topk", 10))
    genre = request.args.get("genre")
    return jsonify(rec.popularity.trending(N=topk, genre=genre))


@app.route("/", methods=["GET"])
def home():
    return """
    <!doctype html>
    <html>
    <head><title>Movie Recommender Test</title></head>
    <body style="font-family:Arial,Helvetica,sans-serif;padding:20px;">
      <h2>Movie Recommender — Test UI</h2>
      <div>
        <label>User id: <input id="uid" value="1" style="width:60px" /></label>
        <label style="margin-left:10px">Topk: <input id="k" value="5" style="width:40px" /></label>
        <button onclick="getRecs()" style="margin-left:10px">Get Recommendations</button>
        <button onclick="getTrending()" style="margin-left:10px">Get Trending</button>
      </div>
      <div style="margin-top:10px;">
        <label>Movie id (for similar): <input id="mid" value="1" style="width:60px" /></label>
        <button onclick="getSimilar()" style="margin-left:10px">Get Similar</button>
      </div>
      <pre id="out" style="background:#f6f6f6;border:1px solid #ddd;padding:12px;margin-top:12px;"></pre>
      <script>
        async function getRecs(){
          const uid = parseInt(document.getElementById('uid').value);
          const k = parseInt(document.getElementById('k').value);
          const res = await fetch('/recommend', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({user_id: uid, topk: k})
          });
          const data = await res.json();
          document.getElementById('out').textContent = JSON.stringify(data, null, 2);
        }
        async function getTrending(){
          const k = parseInt(document.getElementById('k').value);
          const res = await fetch('/trending?topk=' + k);
          const data = await res.json();
          document.getElementById('out').textContent = JSON.stringify(data, null, 2);
        }
        async function getSimilar(){
          const mid = parseInt(document.getElementById('mid').value);
          const k = parseInt(document.getElementById('k').value);
          const res = await fetch('/similar/' + mid + '?topk=' + k);
          const data = await res.json();
          document.getElementById('out').textContent = JSON.stringify(data, null, 2);
        }
      </script>
    </body>
    </html>
    """


def main():
    app.run(host="127.0.0.1", port=5000, debug=True)


if __name__ == "__main__":
    main()
