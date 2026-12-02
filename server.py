import os, base64, json, re
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from openai import AsyncOpenAI

app = FastAPI(title='ROODELL Color AI')
ROOT = Path(__file__).parent
class ImageRequest(BaseModel):
    image: str
    mime: str = 'image/jpeg'
    codes: list[str] = []

@app.get('/')
async def home():
    return FileResponse(ROOT / 'static' / 'index.html')

@app.get('/health')
async def health():
    return {'ok': True, 'vision_configured': bool(os.getenv('OPENAI_API_KEY'))}

@app.post('/api/vision/{kind}')
async def vision(kind: str, req: ImageRequest):
    if kind not in ('recipe','price'):
        raise HTTPException(404, 'Unknown mode')
    if not os.getenv('OPENAI_API_KEY'):
        raise HTTPException(503, 'На сервере не настроен OPENAI_API_KEY')
    if req.mime not in ('image/jpeg','image/png','image/webp'):
        raise HTTPException(400, 'Поддерживаются JPEG, PNG, WEBP')
    if len(req.image) > 14_000_000:
        raise HTTPException(413, 'Слишком большой файл')
    try:
        raw = base64.b64decode(req.image, validate=True)
    except Exception:
        raise HTTPException(400, 'Некорректное изображение')
    if len(raw) > 10_000_000:
        raise HTTPException(413, 'Изображение более 10 МБ')
    if kind == 'recipe':
        instructions = '''Ты распознаёшь рукописные рецепты автомобильной краски. Верни ТОЛЬКО JSON объект: {"color_code":"", "color_name":"", "parts":[{"code":"118","grams":116.4}], "warnings":[]}. Прочитай КАЖДУЮ строку; коды пигментов обычно 01,100,108,118,124,148,146,310,390,340 и т.п. Префиксы BC/CL/CLT не включай в code, но различай их при чтении. Десятичные разделители точка и запятая. Никаких придуманных значений: сомнительные строки вынеси в warnings, не подставляй цифры. Не перепутай цифры 0, 6, 8, 9. Известные коды прайса: ''' + ', '.join(req.codes)
    else:
        instructions = '''Распознай прайс автомобильных пигментов с фотографии. Верни ТОЛЬКО JSON объект {"items":[{"code":"118","name":"BC Базовый белый Challenger BC 3,5","pack":3.5,"price":1377892,"density":null}],"warnings":[]}. Price — стоимость всей упаковки в сумах с НДС. Pack — объём упаковки в литрах. Не путай количество упаковок с объёмом. Сохраняй оригинальные артикулы полностью, включая буквы и начальные нули, как строки JSON. Плотность указывай только если она явно указана в кг/л или г/мл. Если плотность отсутствует, возвращай null. Не придумывай значения. Нечитабельные строки добавляй в warnings.'''
    try:
        client = AsyncOpenAI(api_key=os.environ['OPENAI_API_KEY'])
        result = await client.chat.completions.create(model=os.getenv('OPENAI_VISION_MODEL','gpt-4.1-mini'), temperature=0, response_format={'type':'json_object'}, messages=[{'role':'system','content':instructions},{'role':'user','content':[{'type':'text','text':'Распознай все видимые строки точно, без догадок.'},{'type':'image_url','image_url':{'url':f'data:{req.mime};base64,{req.image}','detail':'high'}}]}], timeout=75)
        data = json.loads(result.choices[0].message.content)
        if kind == 'recipe':
            parts = []
            for p in data.get('parts', []):
                code = re.sub(r'\D','',str(p.get('code','')))
                grams = float(str(p.get('grams',0)).replace(',','.'))
                if code and 0 < grams < 100000:
                    parts.append({'code':code,'grams':grams})
            return {'parts':parts,'color_code':str(data.get('color_code',''))[:80],'color_name':str(data.get('color_name',''))[:120],'warnings':data.get('warnings',[])}
        items = []
        warnings = list(data.get('warnings') or [])
        for p in data.get('items', []):
            code = str(p.get('code') or '').strip()
            name = str(p.get('name') or '').strip()[:250]
            try:
                pack = float(str(p.get('pack')).replace(',', '.'))
                price = float(str(p.get('price')).replace(',', '.'))
                if not code or not name or not (0 < pack < float('inf')) or not (0 <= price < float('inf')):
                    raise ValueError()
            except (ValueError, TypeError):
                warnings.append(f'Проверьте артикул, название, фасовку и цену: {code}')
                continue
            item = {'code': code, 'name': name, 'pack': pack, 'price': price}
            if p.get('density') is not None:
                try:
                    density = float(str(p['density']).replace(',', '.'))
                    if not (0 < density < float('inf')):
                        raise ValueError()
                    item['density'] = density
                except (ValueError, TypeError):
                    warnings.append(f'Проверьте плотность: {code}')
            items.append(item)
        return {'items': items, 'warnings': warnings}
    except Exception as exc:
        raise HTTPException(502, 'Ошибка ИИ-распознавания. Повторите попытку или проверьте настройки сервера.') from exc
from supabase import create_client

@app.get('/api/db-check')
def db_check():
    try:
        db = create_client(
            os.environ['SUPABASE_URL'],
            os.environ['SUPABASE_SECRET_KEY']
        )
        db.table('recipes').select('*').limit(1).execute()
        return {'ok': True, 'database': 'connected'}
    except Exception as exc:
        print("DB CHECK ERROR:", type(exc).__name__,
              getattr(exc, "code", ""), flush=True)
        raise HTTPException(
            503, 'Database connection failed'
        )


import os
import secrets
import base64
from fastapi import Request
from fastapi.responses import Response

@app.middleware("http")
async def require_login(request: Request, call_next):
    username = os.getenv("APP_USERNAME")
    password = os.getenv("APP_PASSWORD")

    if not username or not password:
        return Response(
            "Authorization not configured",
            status_code=503
        )

    expected = "Basic " + base64.b64encode(
        f"{username}:{password}".encode("utf-8")
    ).decode("ascii")

    actual = request.headers.get("Authorization", "")

    if not secrets.compare_digest(
        actual.encode("utf-8"),
        expected.encode("utf-8")
    ):
        return Response(
            "Authorization required",
            status_code=401,
            headers={
                "WWW-Authenticate": 'Basic realm="ROODELL SERVICE"'
            }
        )

    return await call_next(request)


def get_db():
    return create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_SECRET_KEY"]
    )


@app.get("/api/data")
def load_data():
    stage = "get_db"
    try:
        db = get_db()

        stage = "recipes"
        recipes = db.table("recipes").select(
            "*"
        ).execute().data

        stage = "recipe_items"
        items = db.table("recipe_items").select(
            "*"
        ).execute().data

        stage = "pigments"
        pigments = db.table("pigments").select(
            "*"
        ).execute().data

        stage = "app_settings"
        settings = db.table("app_settings").select(
            "*"
        ).eq("id", "main").execute().data

        stage = "suppliers"
        suppliers = db.table("suppliers").select(
            "*"
        ).order("name").execute().data

        stage = "supplier_prices"
        supplier_prices = []
        offset = 0
        page_size = 500

        while True:
            batch = db.table("supplier_prices").select(
                "*"
            ).order("id").range(
                offset, offset + page_size - 1
            ).execute().data

            supplier_prices.extend(batch)

            if len(batch) < page_size:
                break

            offset += page_size

        return {
            "ok": True,
            "recipes": recipes,
            "recipe_items": items,
            "pigments": pigments,
            "app_settings": settings[0] if settings else {},
            "suppliers": suppliers,
            "supplier_prices": supplier_prices
        }

    except Exception as exc:
        print(
            "LOAD DATA ERROR:",
            "STAGE:", stage,
            "TYPE:", type(exc).__name__,
            "CODE:", getattr(exc, "code", None),
            "MESSAGE:", getattr(exc, "message", None),
            "DETAILS:", getattr(exc, "details", None),
            "HINT:", getattr(exc, "hint", None),
            flush=True
        )
        raise HTTPException(
            500, "Ошибка загрузки данных"
        )


from uuid import UUID
from pydantic import BaseModel, Field


class RecipeItemInput(BaseModel):
    pigment_code: str = Field(min_length=1)
    grams: float = Field(gt=0, allow_inf_nan=False)


class RecipeInput(BaseModel):
    id: UUID | None = None
    color_code: str = Field(min_length=1)
    color_name: str = Field(min_length=1)
    items: list[RecipeItemInput] = Field(min_length=1)


@app.post("/api/recipes/save")
def save_recipe(data: RecipeInput):
    try:
        db = get_db()

        result = db.rpc(
            "save_recipe",
            {
                "p_id": str(data.id) if data.id else None,
                "p_color_code": data.color_code,
                "p_color_name": data.color_name,
                "p_items": [
                    {
                        "pigment_code": item.pigment_code,
                        "grams": item.grams
                    }
                    for item in data.items
                ]
            }
        ).execute()

        return {
            "ok": True,
            "id": result.data
        }

    except Exception as exc:
        print(
            "SAVE RECIPE ERROR:",
            type(exc).__name__,
            flush=True
        )
        raise HTTPException(
            500, "Ошибка сохранения рецепта"
        )
class SettingsInput(BaseModel):
    settings: dict
    thinners: dict


@app.post("/api/settings/save")
def save_settings(data: SettingsInput):
    try:
        db = get_db()

        result = db.table("app_settings").update({
            "settings": data.settings,
            "thinners": data.thinners,
            "updated_at": "now()"
        }).eq("id", "main").execute()

        if not result.data:
            raise HTTPException(
                404, "Настройки не найдены"
            )

        return {"ok": True}

    except HTTPException:
        raise

    except Exception as exc:
        print(
            "SAVE SETTINGS ERROR:",
            type(exc).__name__,
            flush=True
        )
        raise HTTPException(
            500, "Ошибка сохранения параметров"
        )



class PigmentInput(BaseModel):
    code: str = Field(min_length=1)
    name: str = Field(min_length=1)
    pack: float = Field(gt=0, allow_inf_nan=False)
    price: float = Field(ge=0, allow_inf_nan=False)
    density: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )

class SupplierInput(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1)
    is_active: bool = True


class SupplierPriceInput(BaseModel):
    supplier_id: str = Field(min_length=1)
    original_code: str = Field(min_length=1)
    alternative_code: str | None = None
    name: str = Field(min_length=1)
    pack: float = Field(gt=0, allow_inf_nan=False)
    price: float = Field(ge=0, allow_inf_nan=False)
    density: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )


class SupplierPriceImportInput(BaseModel):
    supplier_id: str = Field(min_length=1)
    items: list[SupplierPriceInput]
@app.post("/api/suppliers/save")
def save_supplier(data: SupplierInput):
    try:
        db = get_db()
        name = data.name.strip()

        if not name:
            raise HTTPException(
                400, "Укажите название поставщика"
            )

        row = {
            "name": name,
            "is_active": data.is_active,
            "updated_at": "now()"
        }

        if data.id:
            existing = db.table("suppliers").select(
                "*"
            ).eq("id", data.id).execute().data

            if not existing:
                raise HTTPException(
                    404, "Поставщик не найден"
                )

            if existing[0]["is_base"] and not data.is_active:
                raise HTTPException(
                    400, "Базового поставщика нельзя архивировать"
                )

            result = db.table("suppliers").update(
                row
            ).eq("id", data.id).execute()

        else:
            row["is_base"] = False

            result = db.table("suppliers").insert(
                row
            ).execute()

        return {
            "ok": True,
            "supplier": result.data[0]
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            "SAVE SUPPLIER ERROR:",
            type(exc).__name__,
            flush=True
        )
        raise HTTPException(
            500, "Ошибка сохранения поставщика"
        )
@app.post("/api/supplier-prices/save")
def save_supplier_price(data: SupplierPriceInput):
    try:
        db = get_db()

        code = data.original_code.strip()
        name = data.name.strip()

        if not code or not name:
            raise HTTPException(
                400, "Укажите артикул и название"
            )

        suppliers = db.table("suppliers").select(
            "*"
        ).eq("id", data.supplier_id).execute().data

        if not suppliers:
            raise HTTPException(
                404, "Поставщик не найден"
            )

        if not suppliers[0]["is_active"]:
            raise HTTPException(
                400, "Поставщик находится в архиве"
            )

        existing = db.table("supplier_prices").select(
            "*"
        ).eq(
            "supplier_id", data.supplier_id
        ).eq(
            "original_code", code
        ).execute().data

        old = existing[0] if existing else {}

        alternative = (
            data.alternative_code.strip()
            if data.alternative_code is not None
            else old.get("alternative_code", code)
        )

        if not alternative:
            raise HTTPException(
                400, "Альтернативный артикул не может быть пустым"
            )

        if suppliers[0]["is_base"] and alternative != code:
            raise HTTPException(
                400, "У базового поставщика артикулы должны совпадать"
            )

        duplicates = db.table("supplier_prices").select(
            "original_code"
        ).eq(
            "supplier_id", data.supplier_id
        ).eq(
            "alternative_code", alternative
        ).neq(
            "original_code", code
        ).execute().data

        if duplicates:
            raise HTTPException(
                409, "Альтернативный артикул уже используется"
            )

        row = {
            "supplier_id": data.supplier_id,
            "original_code": code,
            "alternative_code": alternative,
            "name": name,
            "pack": data.pack,
            "price": data.price,
            "density": (
                data.density
                if data.density is not None
                else old.get("density") or 1
            ),
            "updated_at": "now()"
        }

        result = db.table("supplier_prices").upsert(
            row,
            on_conflict="supplier_id,original_code"
        ).execute()

        return {
            "ok": True,
            "pigment": result.data[0]
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            "SAVE SUPPLIER PRICE ERROR:",
            type(exc).__name__,
            flush=True
        )
        raise HTTPException(
            500, "Ошибка сохранения позиции прайса"
        )
@app.post("/api/supplier-prices/import")
def import_supplier_prices(data: SupplierPriceImportInput):
    try:
        if not data.items:
            raise HTTPException(
                400, "Прайс не содержит позиций"
            )

        codes = set()

        for item in data.items:
            if item.supplier_id != data.supplier_id:
                raise HTTPException(
                    400, "Поставщики не совпадают"
                )

            code = item.original_code.strip()

            if not code or not item.name.strip():
                raise HTTPException(
                    400, "Укажите артикул и название"
                )

            if code in codes:
                raise HTTPException(
                    400, f"Дубликат артикула: {code}"
                )

            codes.add(code)

        saved = []
        errors = []

        for item in data.items:
            try:
                result = save_supplier_price(item)
                saved.append(result["pigment"])

            except HTTPException as exc:
                errors.append({
                    "code": item.original_code,
                    "error": exc.detail
                })

        return {
            "ok": len(errors) == 0,
            "total": len(data.items),
            "saved_count": len(saved),
            "error_count": len(errors),
            "items": saved,
            "errors": errors
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            "IMPORT SUPPLIER PRICES ERROR:",
            type(exc).__name__,
            flush=True
        )
        raise HTTPException(
            500, "Ошибка импорта прайса"
        )
class SupplierPriceDeleteInput(BaseModel):
    supplier_id: str = Field(min_length=1)
    original_code: str = Field(min_length=1)


@app.post("/api/supplier-prices/delete")
def delete_supplier_price(data: SupplierPriceDeleteInput):
    try:
        db = get_db()

        code = data.original_code.strip()

        if not code:
            raise HTTPException(
                400, "Укажите артикул"
            )

        result = db.table("supplier_prices").delete().eq(
            "supplier_id", data.supplier_id
        ).eq(
            "original_code", code
        ).execute()

        if not result.data:
            raise HTTPException(
                404, "Пигмент не найден"
            )

        return {
            "ok": True,
            "deleted_code": code,
            "supplier_id": data.supplier_id
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            "DELETE SUPPLIER PRICE ERROR:",
            type(exc).__name__,
            flush=True
        )
        raise HTTPException(
            500, "Ошибка удаления позиции прайса"
        )

@app.post("/api/pigments/save")
def save_pigment(data: PigmentInput):
    try:
        db = get_db()

        row = {
            "code": data.code.strip(),
            "name": data.name.strip(),
            "pack": data.pack,
            "price": data.price,
            "price_per_liter": data.price / data.pack,
            "updated_at": "now()"
        }

        if data.density is not None:
            row["density"] = data.density
        else:
            existing = db.table("pigments").select(
                "density"
            ).eq("code", data.code.strip()).execute().data

            if existing:
                row["density"] = existing[0]["density"] or 1
            else:
                row["density"] = 1

        result = db.table("pigments").upsert(
            row, on_conflict="code"
        ).execute()

        return {
            "ok": True,
            "pigment": result.data[0] if result.data else row
        }

    except Exception as exc:
        print(
            "SAVE PIGMENT ERROR:",
            type(exc).__name__,
            flush=True
        )
        raise HTTPException(
            500, "Ошибка сохранения пигмента"
        )
