"""Pydantic schemas shared across nodes (also used as Gemini response schemas)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Part(BaseModel):
    id: str = Field(description="组件编号，如 P1、P2")
    name: str = Field(description="组件名称（简体中文）")
    description: str = Field(
        description="造型 / 材质 / 风格等可建模描述（简体中文）；并写清 3D 走向，"
        "尤其主图看不到的背面/环绕关系（如“环绕腰部一圈”“延伸覆盖后背”“包裹小腿一圈”）"
    )
    symmetric: bool = Field(default=False, description="是否左右对称（对称件算一个组件）")
    boxes: list[list[int]] = Field(
        default_factory=list,
        description="边界框列表，每个为 [ymin, xmin, ymax, xmax]，归一化到 0-1000；"
        "对称件给左右两个框，普通件给一个框",
    )


class Parts(BaseModel):
    parts: list[Part]


# ---- critic 质检相关 ----
class NameFix(BaseModel):
    id: str = Field(description="名称识别错误的组件编号")
    correct_name: str = Field(description="修正后的正确名称（简体中文）")
    reason: str = Field(description="为何判定原名称错误")


class MissingPart(BaseModel):
    name: str = Field(description="漏标组件的名称（简体中文）")
    description: str = Field(description="造型 / 材质 / 风格")
    symmetric: bool = Field(default=False, description="是否左右对称")
    boxes: list[list[int]] = Field(
        description="漏标组件的边界框，[ymin, xmin, ymax, xmax] 0-1000；对称件给两个框"
    )


class DescFix(BaseModel):
    id: str = Field(description="描述需要修正的组件编号")
    correct_description: str = Field(
        description="修正后的描述（简体中文），写清 3D 走向，如“环绕腰部一圈”“延伸覆盖后背”"
    )
    reason: str = Field(description="为何判定原描述有误/不完整（可引用其他角度参考图）")


class Critique(BaseModel):
    complete: bool = Field(description="标注是否已无错误、无遗漏")
    name_fixes: list[NameFix] = Field(default_factory=list, description="需直接改名的组件")
    desc_fixes: list[DescFix] = Field(default_factory=list, description="需修正描述的组件")
    missing: list[MissingPart] = Field(default_factory=list, description="需追加标注的漏件")


# ---- 多图角色分类 ----
class ImageRole(BaseModel):
    index: int = Field(description="图片在输入列表中的序号，从 0 开始")
    role: str = Field(
        description="角色：main(拆解主图)/global_ref(整体参考,如其他角度全身图)/"
        "part_ref(某部件特写)/user_mark(用户手绘框圈标记的图)"
    )
    part_hint: str = Field(default="", description="仅 part_ref：该特写对应的部件名，如“头盔”")
    reason: str = Field(default="", description="判定理由")


class ImageRoles(BaseModel):
    images: list[ImageRole]


# ---- 多轮对话:意图识别 ----
class Action(BaseModel):
    op: str = Field(
        description="操作类型: rename/delete/merge/split/add/edit_desc/set_role/select/regenerate"
    )
    targets: list[str] = Field(default_factory=list, description="涉及的部件编号,如 ['P4','P9']")
    name: str = Field(default="", description="新名称(rename/merge/add)")
    description: str = Field(default="", description="描述(add/edit_desc)")
    note: str = Field(default="", description="自由说明(split 怎么拆 / regenerate 的要求)")
    image_index: int | None = Field(default=None, description="set_role: 指第几张图(从0)")
    role: str = Field(default="", description="set_role: main/global_ref/part_ref/user_mark")
    part_hint: str = Field(default="", description="set_role 为 part_ref 时对应的部件名")
    select_all: bool = Field(default=False, description="select: 是否全选")


class Intent(BaseModel):
    summary: str = Field(description="用一句中文复述你对用户指令的理解(回显确认用)")
    advance: bool = Field(default=False, description="用户是否要进入下一阶段(确认/继续/下一步)")
    actions: list[Action] = Field(default_factory=list, description="本轮要执行的操作,可多个")
    needs_clarification: bool = Field(default=False, description="指令不清是否需要反问")
    clarification: str = Field(default="", description="需要反问时,问用户的话")


# ---- 多轮对话:意图识别 ----
class Action(BaseModel):
    op: str = Field(
        description="操作类型: rename/delete/merge/split/add/edit_desc/set_role/select/regenerate"
    )
    targets: list[str] = Field(default_factory=list, description="涉及的部件编号,如 ['P4','P9']")
    name: str = Field(default="", description="新名称(rename/merge/add)")
    description: str = Field(default="", description="描述(add/edit_desc)")
    note: str = Field(default="", description="自由说明(split 怎么拆 / regenerate 的要求)")
    image_index: int | None = Field(default=None, description="set_role: 指第几张图(从0)")
    role: str = Field(default="", description="set_role: main/global_ref/part_ref/user_mark")
    part_hint: str = Field(default="", description="set_role 为 part_ref 时对应的部件名")
    select_all: bool = Field(default=False, description="select: 是否全选")


class Intent(BaseModel):
    summary: str = Field(description="用一句中文复述你对用户指令的理解(回显确认用)")
    advance: bool = Field(default=False, description="用户是否要进入下一阶段(确认/继续/下一步)")
    actions: list[Action] = Field(default_factory=list, description="本轮要执行的操作,可多个")
    needs_clarification: bool = Field(default=False, description="指令不清是否需要反问")
    clarification: str = Field(default="", description="需要反问时,问用户的话")
