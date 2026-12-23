-- WRO Member (3-085C): 《ダル》, put WRO Member into the Break Zone: Choose 1
-- [Card Name (WRO Commander)]. It cannot be broken this turn.
return {
    activated = {
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ name = "WRO Commander" })
            if target then target:prevent_break() end
        end,
    },
}
