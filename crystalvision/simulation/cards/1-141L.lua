-- Lightning (Lightning, 1-141L): When Lightning enters the field, you may
-- search for 1 [Card Name (Odin)] and add it to your hand.
-- Army of One 《S》《雷》: Until the end of the turn, Lightning gains Haste,
-- First Strike and "When Lightning attacks, choose up to 1 Forward opponent
-- controls. If it is possible, it must block Lightning this turn".
local function must_block(ctx)
    local target = ctx:choose_target({
        kind = "Forward", scope = "opponent", up_to = true,
    })
    if target then
        target:force_block(ctx:source())
    end
end

return {
    -- Printed First Strike/Haste/Brave are only granted by its abilities.
    script_keywords_only = true,
    on_enter = function(ctx)
        if ctx:may() then
            ctx:search_card_name("Odin")
        end
    end,
    activated = {
        cp_cost = { "Lightning" },
        special_discard = true,
        on_resolve = function(ctx)
            local source = ctx:source()
            source:grant_keyword("Haste")
            source:grant_keyword("First Strike")
            source:grant_trigger("attack", must_block)
        end,
    },
}
