-- Queen (3-104C): If you control a [Job (Class Zero Cadet)] other than
-- Queen, Queen gains First Strike.
-- Speedrush 《S》: Queen gains Haste and "Queen cannot be blocked" until the
-- end of the turn.
return {
    conditional_keywords = {
        {
            keyword = "First Strike",
            condition = { scope = "mine", job = "Class Zero Cadet", exclude_self = true, min = 1 },
        },
    },
    activated = {
        special_discard = true,
        on_resolve = function(ctx)
            local source = ctx:source()
            source:grant_keyword("Haste")
            source:grant_keyword("Cannot Be Blocked")
        end,
    },
}
