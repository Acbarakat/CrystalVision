-- Feral Chaos (3-148H): Feral Chaos is also [Card Name (Chaos)] in all
-- situations.
-- Haste First Strike Brave
-- When Feral Chaos attacks or blocks, select 1 Character you control. Put it
-- into the Break Zone.
local function sacrifice(ctx)
    local selected = ctx:select_target({ scope = "mine" })
    if selected then selected:put_in_break_zone() end
end
return {
    also_named = { "Chaos" },
    on_attack = sacrifice,
    on_block = sacrifice,
}
