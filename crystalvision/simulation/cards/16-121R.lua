-- Vesvia (16-121R): EX BURST When Vesvia enters the field, if you control 2 or
-- more [Job (Morze's Soiree Member)], draw 1 card.
-- When Vesvia enters the field, if you control 4 or more [Job (Morze's Soiree
-- Member)], draw 1 card.
local function cheer(ctx)
    local members = ctx:count({ scope = "mine", job = "Morze's Soiree Member" })
    if members >= 4 then
        ctx:draw(2)
    elseif members >= 2 then
        ctx:draw(1)
    end
end
return { on_enter = cheer, on_ex_burst = cheer }
