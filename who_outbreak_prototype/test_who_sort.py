
import requests

url = "https://www.who.int/api/news/diseaseoutbreaknews"

params = {
    "$orderby": "PublicationDate desc",
    "$top": "10",
    "$count": "true",
}

response = requests.get(url, params=params, timeout=30)

print("Status:", response.status_code)
print("Requested URL:", response.url)
response.raise_for_status()

data = response.json()
records = data.get("value", [])

print("Records returned:", len(records))
print("Total count:", data.get("@odata.count"))
print("Next page:", data.get("@odata.nextLink"))
print("\nReports returned by the API:")

for record in records:
    print(record.get("PublicationDate"), "|", record.get("Title"))