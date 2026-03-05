from src.stage1 import parse_misc_soup
from bs4 import BeautifulSoup
html = """<html><body>
          <h1>Software Engineer</h1>
          <div>Sample description</div>
          <meta name="date" content="2024-01-01" />
          </body></html>"""
soup = BeautifulSoup(html, 'lxml')
print(parse_misc_soup(soup))
