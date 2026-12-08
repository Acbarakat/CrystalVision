-- Guy: Brave. Guy cannot become dull by your opponent's Summons or abilities.
return {
    keywords = { "Brave" },
    effect_protection = {
        { effect = "dull", kind = "any", opponent = true },
    },
}
