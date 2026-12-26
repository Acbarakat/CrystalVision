-- Doned (4-065C): 《ダル》: Choose 1 Monster. Dull it or activate it.
local MONSTER = { kind = "Monster" }
return {
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(MONSTER) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(MONSTER)
            if not target then return end
            if ctx:choose_option({ "Dull it", "Activate it" }) == 1 then
                target:dull()
            else
                target:activate()
            end
        end,
    },
}
