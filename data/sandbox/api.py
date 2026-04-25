def calculate_metrics(data, threshold, multiplier):
    results = []
    for item in data:
        if item > threshold:
            results.append(item * multiplier)
    print("Metrics calculated:", len(results))
    return results

def process_request(request_id, payload):
    print("Processing:", request_id)
    return {"id": request_id, "data": payload}
