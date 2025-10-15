import urllib.request
import json

# function for translating from Korean sentences to English sentences
# There is a limitation on the number of available tokens per day.
def from_ko_to_en(ko_text:str) -> str:
    # Client ID & Client Secret발급 경로
    # https://developers.naver.com/main/ -> 상단의 'Application'
    # -> '애플리케이션 등록 (API 이용신청)'
    client_id = "NaverClientID" # 개발자센터에서 발급받은 Client ID 값
    client_secret = "NaverClientSecret" # 개발자센터에서 발급받은 Client Secret 값
    encText = urllib.parse.quote(ko_text)
    data = "source=ko&target=en&text=" + encText
    url = "https://openapi.naver.com/v1/papago/n2mt"
    request = urllib.request.Request(url)
    request.add_header("X-Naver-Client-Id",client_id)
    request.add_header("X-Naver-Client-Secret",client_secret)
    response = urllib.request.urlopen(request, data=data.encode("utf-8"))
    rescode = response.getcode()
    if(rescode==200):
        response_body = response.read()
        response_json = json.loads(response_body.decode('utf-8'))
        translated_text = response_json['message']['result']['translatedText']
        return translated_text
    else:
        return f"Error Code: {rescode}"