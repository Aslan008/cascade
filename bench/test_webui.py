import urllib.request
resp = urllib.request.urlopen('http://127.0.0.1:8080/')
html = resp.read().decode('utf-8', errors='ignore')
for word in ['1200', 'employees', 'get_datetime', 'get_info', 'thinking style']:
    if word in html:
        print(f'FOUND {word} in HTML!')
