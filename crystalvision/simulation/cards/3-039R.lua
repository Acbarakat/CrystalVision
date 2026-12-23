-- Sephiroth (3-039R): EX BURST When Sephiroth is put from the field into the
-- Break Zone, you may search for 1 Dark [Card Name (Sephiroth)] and add it
-- to your hand.
local function search_dark_sephiroth(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ element = "Dark", name = "Sephiroth" })
    if card then ctx:add_to_hand(card) end
end
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() == "break_zone" then search_dark_sephiroth(ctx) end
    end,
    on_ex_burst = search_dark_sephiroth,
}
