-- Shinryu (20-127L): If your opponent controls 3 or more Forwards more than
-- you, the cost required to cast Shinryu is reduced by 3.
-- Brave
-- When Shinryu enters the field, you may search for 1 card and add it to your
-- hand.
-- Tidal Wave 《S》《6》: Break all the Forwards opponent controls. You can only
-- use this ability during your turn.
-- BLOCKED (not scripted): "If your opponent controls 3 or more Forwards more
-- than you, the cost required to cast Shinryu is reduced by 3." (needs a cost
-- reduction conditioned on both players' counts)
return {
    keywords = { "Brave" },
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({}, true)
        if card then ctx:add_to_hand(card) end
    end,
    activated = {
        cp_cost = { "any", "any", "any", "any", "any", "any" },
        special_discard = true,
        turn_only = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent", snapshot = true })) do
                forward:destroy()
            end
        end,
    },
}
