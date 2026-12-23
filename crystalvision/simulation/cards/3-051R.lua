-- Eight (3-051R): When Eight enters the field, choose up to 3 [Job (Class
-- Zero Cadet)] Characters you control. Activate them.
-- Phantom Rush 《S》《風》: During this turn, Eight cannot be chosen by your
-- opponent's Summons or abilities and the next damage dealt to him becomes 0
-- instead.
return {
    on_enter = function(ctx)
        local targets = ctx:choose_targets({
            scope = "mine", job = "Class Zero Cadet", count = 3, up_to = true,
        })
        for _, target in ipairs(targets) do target:activate() end
    end,
    activated = {
        cp_cost = { "Wind" },
        special_discard = true,
        on_resolve = function(ctx)
            local source = ctx:source()
            source:grant_keyword("Cannot Be Chosen By Opponent")
            source:prevent_next_damage()
        end,
    },
}
