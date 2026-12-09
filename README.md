# HWM project website

The `gh-pages` branch contains the static project homepage for
[HorizonRobotics/HWM](https://github.com/HorizonRobotics/HWM). Edit the page
on this branch; keep model and evaluation code on the project branches.

To preview from the repository root:

```sh
git switch gh-pages
python3 -m http.server 8000 --bind 127.0.0.1
```

Open <http://localhost:8000/>. Edit `index.html` for page copy, `assets/js/content.js` for results and demos,
and `assets/css/site.css` for layout. Use relative paths for site assets so they also work under `/HWM/`.

When ready to publish, choose **Settings → Pages → Deploy from a branch**
and select **gh-pages / (root)**. GitHub Pages will then publish subsequent
commits to this branch at <https://horizonrobotics.github.io/HWM/>.
